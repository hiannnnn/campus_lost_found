import {
  pipeline,
  env
} from "https://unpkg.com/@huggingface/transformers@4.3.1";

env.remoteHost = `${window.location.origin}/model-proxy/`;
env.useBrowserCache = true;
env.allowLocalModels = false;

import { createModelFetch } from "./model-download.js";

let activeStatus = null;
env.fetch = createModelFetch(env.fetch || window.fetch.bind(window), {
  origin: window.location.origin,
  onProgress: ({ url, loaded, total }) => {
    if (!activeStatus) return;
    const label = url.includes("paraphrase-multilingual") ? "文本" : "视觉";
    activeStatus.textContent =
      "正在下载" + label + "模型：" + Math.floor(loaded / total * 100) + "%……";
  }
});

const IMAGE_MODEL = "Xenova/dinov2-small";
const TEXT_MODEL = "Xenova/paraphrase-multilingual-MiniLM-L12-v2";

const ATTRIBUTE_WEIGHT = 0.40;
const TEXT_WEIGHT = 0.30;
const VISION_WEIGHT = 0.30;

// 初始实验参数，不代表最优权重或匹配概率
const TEXT_LOW = 0.55;
const TEXT_HIGH = 0.95;
const VISION_LOW = 0.20;
const VISION_HIGH = 0.85;

// 视觉分：DINOv2 patch 局部匹配为主，CLS 全局向量只作兜底。
// 统一把原图按比例放进 224 内容区，再嵌入 256 画布，避免中心裁剪切掉主体。
const IMAGE_LETTERBOX_SIZE = 256;
const IMAGE_MODEL_INPUT = 224;
const IMAGE_LETTERBOX_PAD = (IMAGE_LETTERBOX_SIZE - IMAGE_MODEL_INPUT) / 2;

const VISION_LOCAL_LOW = 0.62;
const VISION_LOCAL_HIGH = 0.92;
const VISION_TOP_FRACTION = 0.10;
const VISION_MIN_MATCH_SIM = 0.45;
const VISION_RATIO_THRESHOLD = 1.08;
const VISION_TOP_WEIGHT = 0.85;
const VISION_MATCH_WEIGHT = 0.15;
const VISION_MATCH_FULL = 0.15;

const VISION_CONFIDENCE_MEDIUM = 0.72;
const VISION_CONFIDENCE_HIGH = 0.85;

// 颜色证据只在失物颜色明确为彩色、且双方图片有足够彩色像素时启用。
const COLOR_MIN_CHROMA_FRAC = 0.15;
const COLOR_LOW = 0.02;
const COLOR_HIGH = 0.25;
const COLOR_WEIGHT = 0.20;
const CHROMATIC_COLOR_PATTERN = /(红|橙|黄|绿|青|蓝|紫|粉|棕|咖|金|彩|卡其)/;

const IMAGE_CACHE_LIMIT = 80;

let imagePipelinePromise = null;
let textPipelinePromise = null;
let busy = false;

const imageAnalysisCache = new Map();
const textVectorCache = new Map();

const zh = {
  loadingModels: "正在加载视觉与文本 AI 模型……",
  fetching: "正在获取候选招领记录……",
  done: "多模态重排完成。分数是实验性排序指标，不是物品相同的概率。",
  noCandidates: "没有可用的候选招领记录。",
  truncated: "当前招领记录较多，本次只对规则预筛选的前 30 条候选进行 AI 重排。",
  imageUnavailable: "图片特征不可用，已按其他可用分数降级计算。",
  noImage: "无图片",
  fused: "融合分数",
  attribute: "属性分",
  text: "文本语义分",
  visual: "视觉分",
  penalty: "冲突惩罚",
  reasons: "原因",
  detail: "查看招领详情",
  rank: "排名",
  category: "类别",
  location: "地点",
  date: "日期"
};

function setHtmlStatus(element, html) {
  // 只用于本文件内固定的 HTML，不传入用户输入内容
  element.innerHTML = html;
}

function getImagePipeline() {
  if (!imagePipelinePromise) {
    imagePipelinePromise = pipeline(
      "image-feature-extraction",
      IMAGE_MODEL,
      { device: "wasm", dtype: "q8" }
    ).catch(error => {
      imagePipelinePromise = null;
      throw error;
    });
  }

  return imagePipelinePromise;
}

function getTextPipeline() {
  if (!textPipelinePromise) {
    textPipelinePromise = pipeline(
      "feature-extraction",
      TEXT_MODEL,
      { device: "wasm", dtype: "q8" }
    ).catch(error => {
      textPipelinePromise = null;
      throw error;
    });
  }

  return textPipelinePromise;
}

function cosine(a, b) {
  if (!a || !b || !a.length || a.length !== b.length) {
    return null;
  }

  let dot = 0;
  let normA = 0;
  let normB = 0;

  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }

  if (normA === 0 || normB === 0) {
    return null;
  }

  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

function scaleSimilarity(raw, low, high) {
  if (
    raw === null ||
    raw === undefined ||
    !Number.isFinite(raw)
  ) {
    return null;
  }

  return Math.max(
    0,
    Math.min(1, (raw - low) / (high - low))
  ) * 100;
}

function imageOutputToFeature(output) {
  const dims = output?.dims;
  const data = output?.data;

  if (!dims || !data || data.length === 0) {
    throw new Error("图片模型没有返回有效特征。");
  }

  // 预期形状：[1, token 数量, 特征维度]；第 0 个 token 是 CLS，其余是 patch。
  if (dims.length === 3 && dims[0] === 1) {
    const tokenCount = dims[1];
    const hiddenSize = dims[2];
    const cls = new Float32Array(hiddenSize);
    let clsNorm = 0;

    for (let j = 0; j < hiddenSize; j++) {
      const value = Number(data[j]) || 0;
      cls[j] = value;
      clsNorm += value * value;
    }

    if (clsNorm > 0) {
      const inverse = 1 / Math.sqrt(clsNorm);
      for (let j = 0; j < hiddenSize; j++) cls[j] *= inverse;
    }

    const patchCount = Math.max(0, tokenCount - 1);
    const patches = new Float32Array(patchCount * hiddenSize);

    for (let token = 1; token < tokenCount; token++) {
      const sourceOffset = token * hiddenSize;
      const targetOffset = (token - 1) * hiddenSize;
      let patchNorm = 0;

      for (let j = 0; j < hiddenSize; j++) {
        const value = Number(data[sourceOffset + j]) || 0;
        patches[targetOffset + j] = value;
        patchNorm += value * value;
      }

      if (patchNorm > 0) {
        const inverse = 1 / Math.sqrt(patchNorm);
        for (let j = 0; j < hiddenSize; j++) {
          patches[targetOffset + j] *= inverse;
        }
      }
    }

    return { cls, patches, patchCount, hiddenSize };
  }

  // 某些模型输出为单个全局向量，此时只能走 CLS 兜底路径。
  if (dims.length === 2 && dims[0] === 1) {
    const hiddenSize = dims[1];
    const cls = new Float32Array(hiddenSize);
    let norm = 0;

    for (let j = 0; j < hiddenSize; j++) {
      const value = Number(data[j]) || 0;
      cls[j] = value;
      norm += value * value;
    }

    if (norm > 0) {
      const inverse = 1 / Math.sqrt(norm);
      for (let j = 0; j < hiddenSize; j++) cls[j] *= inverse;
    }

    return { cls, patches: null, patchCount: 0, hiddenSize };
  }

  throw new Error(
    "不支持的图片特征形状：" + dims.join(" × ")
  );
}

function textOutputToVector(output) {
  const dims = output?.dims;
  const data = output?.data;

  if (!dims || !data || data.length === 0) {
    throw new Error("文本模型没有返回有效特征。");
  }

  if (dims.length === 2 && dims[0] === 1) {
    return Array.from(data);
  }

  // 兼容返回 token 特征的情况
  if (dims.length === 3 && dims[0] === 1) {
    const tokenCount = dims[1];
    const hiddenSize = dims[2];
    const vector = new Array(hiddenSize).fill(0);

    for (let token = 0; token < tokenCount; token++) {
      const offset = token * hiddenSize;

      for (let j = 0; j < hiddenSize; j++) {
        vector[j] += data[offset + j] / tokenCount;
      }
    }

    return vector;
  }

  throw new Error(
    "不支持的文本特征形状：" + dims.join(" × ")
  );
}

function isChromaticColor(value) {
  return CHROMATIC_COLOR_PATTERN.test(String(value || ""));
}

function loadImageElement(url) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.decoding = "async";
    image.crossOrigin = "anonymous";
    image.onload = () => resolve(image);
    image.onerror = () => reject(
      new Error("图片加载失败（可能不允许跨域读取）")
    );
    image.src = url;
  });
}

function buildLetterboxCanvas(image) {
  const canvas = document.createElement("canvas");
  canvas.width = IMAGE_LETTERBOX_SIZE;
  canvas.height = IMAGE_LETTERBOX_SIZE;
  const context = canvas.getContext("2d");
  const width = image.naturalWidth || image.width;
  const height = image.naturalHeight || image.height;

  if (!width || !height) {
    throw new Error("图片尺寸无效。");
  }

  context.fillStyle = "#7c7c7c";
  context.fillRect(0, 0, IMAGE_LETTERBOX_SIZE, IMAGE_LETTERBOX_SIZE);

  const scale = Math.min(
    IMAGE_MODEL_INPUT / width,
    IMAGE_MODEL_INPUT / height
  );
  const drawWidth = Math.max(1, Math.round(width * scale));
  const drawHeight = Math.max(1, Math.round(height * scale));
  const offsetX =
    IMAGE_LETTERBOX_PAD + (IMAGE_MODEL_INPUT - drawWidth) / 2;
  const offsetY =
    IMAGE_LETTERBOX_PAD + (IMAGE_MODEL_INPUT - drawHeight) / 2;

  // 先把整张图按比例缩进 224×224 内容区，再居中放到 256 画布；
  // DINOv2 处理器的 256→224 中心裁剪正好落在内容区，不会切掉边缘主体。
  context.drawImage(
    image,
    offsetX,
    offsetY,
    drawWidth,
    drawHeight
  );

  return canvas;
}

function imageColorStats(canvas) {
  const context = canvas.getContext("2d", {
    willReadFrequently: true
  });
  const { data } = context.getImageData(
    0,
    0,
    IMAGE_LETTERBOX_SIZE,
    IMAGE_LETTERBOX_SIZE
  );
  const histogram = new Float32Array(12);
  const totalPixels = IMAGE_LETTERBOX_SIZE * IMAGE_LETTERBOX_SIZE;
  let chromaticPixels = 0;

  for (let i = 0; i < data.length; i += 4) {
    const r = data[i] / 255;
    const g = data[i + 1] / 255;
    const b = data[i + 2] / 255;
    const max = Math.max(r, g, b);
    const min = Math.min(r, g, b);
    const value = max;
    const saturation = max > 0 ? (max - min) / max : 0;

    if (!(saturation > 0.25 && value > 0.15)) continue;

    const delta = max - min;
    let hue;

    if (max === r) {
      hue = ((g - b) / delta) % 6;
    } else if (max === g) {
      hue = (b - r) / delta + 2;
    } else {
      hue = (r - g) / delta + 4;
    }

    hue *= 60;
    if (hue < 0) hue += 360;

    histogram[Math.min(11, Math.floor(hue / 30))] += 1;
    chromaticPixels += 1;
  }

  if (chromaticPixels > 0) {
    for (let i = 0; i < histogram.length; i++) {
      histogram[i] /= chromaticPixels;
    }
  }

  return {
    histogram,
    chromaFraction: chromaticPixels / totalPixels
  };
}

function colorCosine(a, b) {
  if (!a || !b) return 0;

  let dot = 0;
  let normA = 0;
  let normB = 0;

  for (let i = 0; i < a.histogram.length; i++) {
    dot += a.histogram[i] * b.histogram[i];
    normA += a.histogram[i] * a.histogram[i];
    normB += b.histogram[i] * b.histogram[i];
  }

  if (!normA || !normB) return 0;
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

function patchSimilarity(a, b) {
  const countA = a.patchCount;
  const countB = b.patchCount;
  const size = a.hiddenSize;
  const bestPerPatch = new Float32Array(countA);
  let matchCount = 0;

  for (let i = 0; i < countA; i++) {
    const offsetA = i * size;
    let best = -Infinity;
    let second = -Infinity;

    for (let j = 0; j < countB; j++) {
      const offsetB = j * size;
      let dot = 0;

      for (let k = 0; k < size; k++) {
        dot += a.patches[offsetA + k] * b.patches[offsetB + k];
      }

      if (dot > best) {
        second = best;
        best = dot;
      } else if (dot > second) {
        second = dot;
      }
    }

    bestPerPatch[i] = best;

    if (
      best >= VISION_MIN_MATCH_SIM &&
      best / Math.max(second, 1e-6) >= VISION_RATIO_THRESHOLD
    ) {
      matchCount += 1;
    }
  }

  const sorted = Array.from(bestPerPatch).sort((x, y) => y - x);
  const topCount = Math.max(
    1,
    Math.ceil(countA * VISION_TOP_FRACTION)
  );
  let topSum = 0;

  for (let i = 0; i < topCount; i++) topSum += sorted[i];

  return {
    topMean: topSum / topCount,
    matchRate: matchCount / countA
  };
}

async function getImageAnalysis(url, extractor) {
  if (!url) return null;

  if (imageAnalysisCache.has(url)) {
    return imageAnalysisCache.get(url);
  }

  const image = await loadImageElement(url);
  const canvas = buildLetterboxCanvas(image);
  const dataUrl = canvas.toDataURL("image/jpeg", 0.92);
  const output = await extractor(dataUrl);
  const feature = imageOutputToFeature(output);
  const analysis = {
    cls: feature.cls,
    patches: feature.patches,
    patchCount: feature.patchCount,
    hiddenSize: feature.hiddenSize,
    color: imageColorStats(canvas)
  };

  if (imageAnalysisCache.size >= IMAGE_CACHE_LIMIT) {
    const oldest = imageAnalysisCache.keys().next().value;
    imageAnalysisCache.delete(oldest);
  }

  imageAnalysisCache.set(url, analysis);
  return analysis;
}

function compareImageAnalyses(
  lostAnalysis,
  foundAnalysis,
  lostColor
) {
  const clsCosine = cosine(
    lostAnalysis.cls,
    foundAnalysis.cls
  );
  const colorRaw = colorCosine(
    lostAnalysis.color,
    foundAnalysis.color
  );
  const colorUsed =
    isChromaticColor(lostColor) &&
    lostAnalysis.color.chromaFraction >= COLOR_MIN_CHROMA_FRAC &&
    foundAnalysis.color.chromaFraction >= COLOR_MIN_CHROMA_FRAC;
  const colorScore = colorUsed
    ? scaleSimilarity(colorRaw, COLOR_LOW, COLOR_HIGH)
    : null;

  if (
    lostAnalysis.patches &&
    foundAnalysis.patches &&
    lostAnalysis.patchCount > 0 &&
    foundAnalysis.patchCount > 0
  ) {
    const local = patchSimilarity(
      lostAnalysis,
      foundAnalysis
    );
    const localRaw =
      VISION_TOP_WEIGHT * local.topMean +
      VISION_MATCH_WEIGHT *
        Math.min(1, local.matchRate / VISION_MATCH_FULL);
    const localScore = scaleSimilarity(
      localRaw,
      VISION_LOCAL_LOW,
      VISION_LOCAL_HIGH
    );
    let visualScore = localScore;

    if (colorUsed && colorScore !== null) {
      visualScore =
        (1 - COLOR_WEIGHT) * localScore +
        COLOR_WEIGHT * colorScore;
    }

    const confidence =
      localRaw >= VISION_CONFIDENCE_HIGH
        ? "high"
        : localRaw >= VISION_CONFIDENCE_MEDIUM
          ? "medium"
          : "low";

    return {
      cls: clsCosine,
      raw: localRaw,
      localRaw,
      localScore,
      topMean: local.topMean,
      matchRate: local.matchRate,
      colorRaw,
      colorUsed,
      colorScore,
      mode: "local",
      confidence,
      usable: confidence !== "low",
      score: visualScore
    };
  }

  // 没有 patch 特征时退回 CLS 全局余弦，保证旧模型/旧输出仍可用。
  const globalScore = scaleSimilarity(
    clsCosine,
    VISION_LOW,
    VISION_HIGH
  );
  let visualScore = globalScore;

  if (
    colorUsed &&
    colorScore !== null &&
    globalScore !== null
  ) {
    visualScore =
      (1 - COLOR_WEIGHT) * globalScore +
      COLOR_WEIGHT * colorScore;
  }

  return {
    cls: clsCosine,
    raw: clsCosine,
    localRaw: null,
    localScore: null,
    topMean: null,
    matchRate: null,
    colorRaw,
    colorUsed,
    colorScore,
    mode: "global",
    confidence: "medium",
    usable: visualScore !== null,
    score: visualScore
  };
}

async function getTextVector(text, extractor) {
  const value = String(text || "").trim();

  if (!value) return null;

  if (textVectorCache.has(value)) {
    return textVectorCache.get(value);
  }

  const output = await extractor(value, {
    pooling: "mean",
    normalize: true
  });

  const vector = textOutputToVector(output);

  textVectorCache.set(value, vector);

  return vector;
}

async function semanticTextScore(lost, found, extractor) {
  const parts = [];

  let nameRaw = null;
  let descriptionRaw = null;

  // 比较物品名称
  if (lost.item_name && found.item_name) {
    const a = await getTextVector(
      "物品名称：" + lost.item_name,
      extractor
    );

    const b = await getTextVector(
      "物品名称：" + found.item_name,
      extractor
    );

    nameRaw = cosine(a, b);

    const score = scaleSimilarity(
      nameRaw,
      TEXT_LOW,
      TEXT_HIGH
    );

    if (score !== null) {
      parts.push([0.65, score]);
    }
  }

  // 比较物品描述
  if (lost.description && found.description) {
    const a = await getTextVector(
      "物品描述：" + lost.description,
      extractor
    );

    const b = await getTextVector(
      "物品描述：" + found.description,
      extractor
    );

    descriptionRaw = cosine(a, b);

    const score = scaleSimilarity(
      descriptionRaw,
      TEXT_LOW,
      TEXT_HIGH
    );

    if (score !== null) {
      parts.push([0.35, score]);
    }
  }

  if (!parts.length) {
    return {
      score: null,
      nameRaw,
      descriptionRaw
    };
  }

  const weightSum = parts.reduce(
    (sum, part) => sum + part[0],
    0
  );

  const score = parts.reduce(
    (sum, part) => sum + part[0] * part[1],
    0
  ) / weightSum;

  return {
    score,
    nameRaw,
    descriptionRaw
  };
}

function fuse(
  attributeScore,
  textScore,
  visualScore,
  penalty,
  visualUsable = true
) {
  const components = [
    [ATTRIBUTE_WEIGHT, attributeScore],
    [TEXT_WEIGHT, textScore],
    ...(visualUsable ? [[VISION_WEIGHT, visualScore]] : [])
  ].filter(item =>
    item[1] !== null &&
    item[1] !== undefined &&
    Number.isFinite(item[1])
  );

  if (!components.length) {
    return { base: 0, final: 0 };
  }

  const weightSum = components.reduce(
    (sum, item) => sum + item[0],
    0
  );

  const base = components.reduce(
    (sum, item) => sum + item[0] * item[1],
    0
  ) / weightSum;

  return {
    base,
    final: Math.max(
      0,
      Math.min(100, base - (Number(penalty) || 0))
    )
  };
}

function addMetric(parent, labelText, value) {
  const row = document.createElement("div");
  row.className = "ai-result-meta";

  const label = document.createElement("span");
  label.textContent = labelText;

  const valueNode = document.createElement("span");
  valueNode.textContent = value;

  row.append(label, valueNode);
  parent.appendChild(row);
}

function renderResults(container, ranked, response) {
  container.replaceChildren();
  container.classList.remove("hidden");

  const heading = document.createElement("h4");
  heading.textContent = "AI 多模态重排结果";
  container.appendChild(heading);

  const note = document.createElement("p");
  note.className = "ai-match-note";
  note.textContent =
    "分数是实验性排序指标，不是物品相同的概率。视觉分以 DINOv2 局部块匹配为主，并结合颜色证据；置信不足时会标为“弱”且不参与融合。";
  container.appendChild(note);

  if (response.truncated) {
    const limited = document.createElement("p");
    limited.className = "ai-match-note";
    limited.textContent = zh.truncated;
    container.appendChild(limited);
  }

  if (!ranked.length) {
    const empty = document.createElement("p");
    empty.textContent = zh.noCandidates;
    container.appendChild(empty);
    return;
  }

  const list = document.createElement("div");
  list.className = "ai-result-list";

  ranked.slice(0, 5).forEach((candidate, index) => {
    const card = document.createElement("article");
    card.className = "ai-result-card";

    if (candidate.image_url) {
      const image = document.createElement("img");

      image.src = candidate.image_url;
      image.alt = candidate.item_name || "招领物品";
      image.loading = "lazy";

      image.onerror = () => image.remove();

      card.appendChild(image);
    }

    const title = document.createElement("strong");
    title.textContent = candidate.item_name || "未命名物品";
    card.appendChild(title);

    const score = document.createElement("div");
    score.className = "ai-result-score";
    score.textContent =
      "融合分数：" + candidate.fused_score.toFixed(2);

    card.appendChild(score);

    addMetric(card, "排名：", String(index + 1));
    addMetric(card, "类别：", candidate.category || "-");
    addMetric(card, "地点：", candidate.location || "-");

    addMetric(
      card,
      "属性分：",
      candidate.attribute_score === null
        ? "不可用"
        : candidate.attribute_score.toFixed(2)
    );

    addMetric(
      card,
      "文本语义分：",
      candidate.text_score === null
        ? "不可用（" + (candidate.text_unavailable_reason || "未知原因").slice(0, 180) + "）"
        : candidate.text_score.toFixed(2)
    );

    addMetric(
      card,
      "视觉分：",
      candidate.visual_score === null
        ? "不可用（" + (candidate.visual_unavailable_reason || "未知原因").slice(0, 180) + "）"
        : candidate.visual_score.toFixed(2) +
          (candidate.visual_used === false ? "（弱证据，未参与融合）" : "")
    );

    if (candidate.visual_details) {
      const details = candidate.visual_details;
      const evidence = [];

      if (details.mode === "local") {
        evidence.push(
          "局部 " + details.localRaw.toFixed(2) +
          "（匹配率 " + details.matchRate.toFixed(2) + "）"
        );
        evidence.push(
          details.colorUsed && details.colorCos !== null
            ? "颜色 " + details.colorCos.toFixed(2)
            : "颜色未启用"
        );
      } else {
        evidence.push("全局余弦 " + Number(details.cls).toFixed(2));
      }

      const confidenceLabels = {
        high: "高",
        medium: "中",
        low: "低"
      };
      evidence.push(
        "置信 " +
        (confidenceLabels[details.confidence] || details.confidence)
      );

      addMetric(card, "视觉证据：", evidence.join(" · "));
    }

    addMetric(
      card,
      "冲突惩罚：",
      String(candidate.conflict_penalty || 0)
    );

    const reasons = document.createElement("div");
    reasons.className = "ai-result-meta";

    const allReasons = [];

    if (Array.isArray(candidate.attribute_reasons)) {
      allReasons.push(...candidate.attribute_reasons);
    }

    if (Array.isArray(candidate.penalty_reasons)) {
      allReasons.push(...candidate.penalty_reasons);
    }

    reasons.textContent = allReasons.length
      ? allReasons.join("；")
      : "-";

    card.appendChild(reasons);

    const link = document.createElement("a");
    link.className = "btn btn-primary btn-small mt-12";
    link.href = candidate.detail_url;
    link.textContent = zh.detail;

    card.appendChild(link);
    list.appendChild(card);
  });

  container.appendChild(list);
}

async function scoreCandidate(lost, candidate, models) {
  let textScore = null;
  let nameRaw = null;
  let descriptionRaw = null;
  let visualScore = null;
  let visualRaw = null;
  let visualUsed = false;
  let visualDetails = null;
  let textReason = models.text ? "没有可比较的名称或描述" : "文本模型加载失败";
  let visualReason = !lost.image_url ? "失物未提供图片"
    : !candidate.image_url ? "招领未提供图片"
    : !models.image ? "视觉模型加载失败" : "图片特征无有效相似度";

  // 文本语义模型
  if (models.text) {
    try {
      const semantic = await semanticTextScore(
        lost,
        candidate,
        models.text
      );

      textScore = semantic.score;
      nameRaw = semantic.nameRaw;
      descriptionRaw = semantic.descriptionRaw;
    } catch (error) {
      textReason = "文本推理失败：" + (error?.message || String(error));
      console.warn(
        "文本特征计算失败：",
        candidate.id,
        error
      );
    }
  }

  // 视觉模型
  if (
    models.image &&
    lost.image_url &&
    candidate.image_url
  ) {
    try {
      const lostAnalysis = await getImageAnalysis(
        lost.image_url,
        models.image
      );

      const foundAnalysis = await getImageAnalysis(
        candidate.image_url,
        models.image
      );

      const visual = compareImageAnalyses(
        lostAnalysis,
        foundAnalysis,
        lost.color
      );

      visualRaw = visual.raw;
      visualScore = visual.score;
      visualUsed = visual.usable && visualScore !== null;
      visualDetails = {
        mode: visual.mode,
        localRaw: visual.localRaw,
        topMean: visual.topMean,
        matchRate: visual.matchRate,
        colorCos: visual.colorRaw,
        colorUsed: visual.colorUsed,
        cls: visual.cls,
        confidence: visual.confidence
      };
    } catch (error) {
      visualReason = "图片读取或推理失败：" + (error?.message || String(error));
      console.warn(
        "图片特征计算失败：",
        candidate.id,
        error
      );
    }
  }

  const fused = fuse(
    candidate.attribute_score,
    textScore,
    visualScore,
    candidate.conflict_penalty,
    visualUsed
  );

  return {
    ...candidate,
    text_score: textScore,
    text_unavailable_reason: textScore === null ? textReason : null,
    visual_unavailable_reason: visualScore === null ? visualReason : null,
    name_semantic_cosine: nameRaw,
    description_semantic_cosine: descriptionRaw,
    raw_visual_cosine: visualRaw,
    visual_score: visualScore,
    visual_used: visualUsed,
    visual_details: visualDetails,
    visual_mode: visualDetails ? visualDetails.mode : null,
    visual_confidence: visualDetails ? visualDetails.confidence : null,
    base_fused_score: fused.base,
    fused_score: fused.final
  };
}

async function runForButton(button) {
  const status = button
    .closest(".match-lost")
    ?.querySelector(".ai-match-status");

  const resultsId = button.dataset.resultsId;
  const container = document.getElementById(resultsId);

  if (!container || !button.dataset.apiUrl) {
    return;
  }

  button.disabled = true;
  activeStatus = status;

  if (status) {
    status.textContent = zh.fetching;
  }

  container.classList.remove("hidden");
  container.replaceChildren();

  try {
    let payload = null;
    let lastApiError = null;

    // Supabase 偶尔会在 15 秒左右超时；服务端已加重试，前端再兜底重试两次，
    // 避免把一次慢查询误报成“失物不存在”而中断整次匹配。
    for (let attempt = 0; attempt < 3; attempt += 1) {
      try {
        const response = await fetch(
          button.dataset.apiUrl,
          {
            headers: {
              Accept: "application/json"
            }
          }
        );

        const body = await response.json().catch(() => ({}));

        if (response.ok) {
          payload = body;
          break;
        }

        lastApiError = new Error(
          body.error ||
          ("候选请求失败：" + response.status)
        );

        if (response.status < 500 && response.status !== 404) {
          break;
        }
      } catch (error) {
        lastApiError = error;
      }

      if (attempt < 2) {
        await new Promise(resolve => setTimeout(resolve, 1500));
      }
    }

    if (!payload) {
      throw lastApiError || new Error("候选请求失败");
    }

    if (!payload.candidates?.length) {
      renderResults(container, [], payload);

      if (status) {
        status.textContent = zh.noCandidates;
      }

      return;
    }

    if (status) {
      status.textContent = zh.loadingModels;
    }

    // 同时加载两个浏览器模型
    const [imageResult, textResult] =
      await Promise.allSettled([
        getImagePipeline(),
        getTextPipeline()
      ]);

    const loadErrors = [];
    if (imageResult.status === "rejected") {
      console.error("视觉模型加载失败：", imageResult.reason);
      loadErrors.push("视觉模型：" + (imageResult.reason?.message || String(imageResult.reason)));
    }
    if (textResult.status === "rejected") {
      console.error("文本模型加载失败：", textResult.reason);
      loadErrors.push("文本模型：" + (textResult.reason?.message || String(textResult.reason)));
    }

    const models = {
      image: imageResult.status === "fulfilled"
        ? imageResult.value
        : null,

      text: textResult.status === "fulfilled"
        ? textResult.value
        : null
    };

    if (!models.image && !models.text) {
      throw new Error(
        "视觉和文本模型都加载失败。" + loadErrors.join("；")
      );
    }

    const ranked = [];

    for (
      let i = 0;
      i < payload.candidates.length;
      i++
    ) {
      if (status) {
        status.textContent =
          `正在计算候选 ${i + 1} / ${payload.candidates.length}……`;
      }

      ranked.push(
        await scoreCandidate(
          payload.lost,
          payload.candidates[i],
          models
        )
      );
    }

    // 按融合分数从高到低排序
    ranked.sort(
      (a, b) =>
        b.fused_score - a.fused_score ||
        b.rule_score - a.rule_score
    );

    renderResults(container, ranked, payload);

    const visualCount = ranked.filter(
      item => item.visual_score !== null
    ).length;

    const visualWeakCount = ranked.filter(
      item => item.visual_score !== null && item.visual_used === false
    ).length;

    const textCount = ranked.filter(
      item => item.text_score !== null
    ).length;

    const messages = loadErrors.map(message => message.slice(0, 240));
    if (!textCount && models.text) messages.push("文本推理未得到有效分数，请查看结果卡片和控制台。");
    if (!visualCount && models.image) messages.push("视觉未得到有效分数，请检查双方图片及结果卡片。");

    if (status) {
      status.textContent =
        zh.done +
        `（文本：${textCount}/${ranked.length}，` +
        `图片：${visualCount}/${ranked.length}` +
        (visualWeakCount
          ? `，其中弱证据 ${visualWeakCount} 条未参与融合`
          : "") +
        "）" +
        (messages.length ? "部分分数不可用：" + messages.join("；") : "");
    }
  } catch (error) {
    console.error("AI 匹配失败：", error);

    container.replaceChildren();
    container.classList.remove("hidden");

    const errorBox = document.createElement("p");
    errorBox.className = "ai-match-note";

    errorBox.textContent =
      "AI 匹配失败：" +
      (error?.message || String(error)) +
      "。原有规则匹配结果仍然可用。";

    container.appendChild(errorBox);

    if (status) {
      status.textContent =
        "AI 匹配失败，原有规则匹配仍然可用。";
    }
  } finally {
    activeStatus = null;
    button.disabled = false;
  }
}

document
  .querySelectorAll(".ai-match-button")
  .forEach(button => {
    button.addEventListener("click", () => {
      if (busy) return;

      busy = true;

      document
        .querySelectorAll(".ai-match-button")
        .forEach(item => {
          item.disabled = true;
        });

      runForButton(button).finally(() => {
        busy = false;

        document
          .querySelectorAll(".ai-match-button")
          .forEach(item => {
            item.disabled = false;
          });
      });
    });
  });
