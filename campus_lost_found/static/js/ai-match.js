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
const featureDrafts = new Map();

const FEATURE_DRAFT_LIMIT = 64;

function csrfToken() {
  return (
    document.querySelector('meta[name="csrf-token"]')?.content || ""
  );
}

const zh = {
  loadingModels: "正在加载视觉与文本 AI 模型……",
  fetching: "正在获取候选招领记录……",
  done: "多模态重排完成。分数是实验性排序指标，不是物品相同的概率。",
  noCandidates: "没有可用的候选招领记录。",
  truncated: "本次保留规则前 30 条，另外从语义前 10 条中补充未重复的物品。",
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
  let nameVectorA = null;
  let nameVectorB = null;
  let descriptionVectorA = null;
  let descriptionVectorB = null;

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

    nameVectorA = a;
    nameVectorB = b;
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

    descriptionVectorA = a;
    descriptionVectorB = b;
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
      descriptionRaw,
      nameVectorA,
      nameVectorB,
      descriptionVectorA,
      descriptionVectorB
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
    descriptionRaw,
    nameVectorA,
    nameVectorB,
    descriptionVectorA,
    descriptionVectorB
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

async function sendEvent(token, fields = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 12000);
  try {
    const response = await fetch("/api/match-event", {
      method:"POST",signal:controller.signal,
      headers:{"Content-Type":"application/json","X-CSRF-Token":csrfToken()},
      body:JSON.stringify({token,...fields})
    });
    if (!response.ok) throw new Error((await response.json().catch(()=>({}))).error || "请刷新后重试");
  } finally {
    clearTimeout(timer);
  }
}

function addVote(card, response, candidate) {
  if (!response.event_token) return;
  const box = document.createElement("div");
  box.className = "svc-vote";
  const status = document.createElement("small");
  status.setAttribute("role","status");
  status.textContent = response.can_feedback ? "这两条记录是同一件物品吗？" : "验证查询物品的管理码后可反馈";
  box.append(status);
  card.append(box);
  if (!response.can_feedback) {
    const link = document.createElement("a");
    link.href = "/manage?kind="+response.query_kind+"&item_id="+response.query.id;
    link.textContent = "验证我的发布";
    box.append(link);
    return;
  }
  for (const matched of [true,false]) {
    const btn = document.createElement("button");
    btn.className = "btn btn-secondary btn-small";
    btn.type = "button";
    btn.textContent = matched ? "是同一件" : "不是这件";
    btn.setAttribute("aria-pressed","false");
    btn.onclick = async () => {
      const buttons=box.querySelectorAll("button");
      buttons.forEach(b=>b.disabled=true);
      status.textContent="正在保存…";
      try {
        await sendEvent(response.event_token,{candidate_id:candidate.id,matched});
        buttons.forEach(b=>b.setAttribute("aria-pressed",String(b===btn)));
        status.textContent="已记录，可更改。认领需另行申请核验。";
      } catch(err) {
        status.textContent=err.name==="AbortError"?"连接超时，请重试":err.message;
      } finally {
        buttons.forEach(b=>b.disabled=false);
      }
    };
    box.append(btn);
  }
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

  const cache = response.feature_cache;
  const cacheNote = document.createElement("p");
  cacheNote.className = "ai-match-note";
  if (cache?.available) {
    cacheNote.textContent =
      "特征缓存已启用：查询项" +
      (cache.query_cached ? "已命中" : "未命中") +
      "，候选命中 " +
      cache.candidate_cached +
      "/" +
      response.candidates.length +
      (cache.semantic_added
        ? "，语义补充 " + cache.semantic_added + " 条"
        : "") +
      "，复用文本评分 " + (cache.text_reused || 0) + " 条。图片局部特征仍在本机比较。";
  } else {
    cacheNote.textContent =
      cache?.writable
        ? "这件物品暂无有效缓存，将实时计算并保存可用特征。"
        : "特征服务暂不可用，已切换为实时计算。";
  }
  container.appendChild(cacheNote);

  if (response.truncated) {
    const limited = document.createElement("p");
    limited.className = "ai-match-note";
    limited.textContent = zh.truncated + " 本次共比较 " + response.candidates.length + " 条。";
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
      image.alt =
        candidate.item_name ||
        (response.candidate_kind === "lost" ? "失物" : "招领") + "物品";
      image.loading = "lazy";

      image.decoding = "async";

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
    link.textContent =
      "查看" +
      (response.candidate_kind === "lost" ? "失物" : "招领") +
      "详情";

    card.appendChild(link);
    addVote(card,response,candidate);
    list.appendChild(card);
  });

  container.appendChild(list);
}

function rememberFeatureDraft(item, kind, ticket, analysis, nameVector, descriptionVector) {
  if (!item || !kind || !ticket || !item.id) return;
  if (item.text_cached && (item.image_cached || !item.image_url)) return;
  if (item.image_cached) analysis = null;
  if (item.text_cached) {
    nameVector = null;
    descriptionVector = null;
  }

  const numericId = Number(item.id);
  if (!Number.isFinite(numericId) || numericId <= 0) return;

  const draft = {
    item_kind: kind,
    item_id: numericId,
    feature_ticket: String(ticket)
  };

  if (analysis?.cls?.length) {
    draft.image_embedding = Array.from(analysis.cls);
  }

  if (analysis?.color) {
    const histogram = Array.from(analysis.color.histogram || []);
    const chroma = Number(analysis.color.chromaFraction);
    if (histogram.length === 12 && Number.isFinite(chroma)) {
      draft.color_features = {
        bins: histogram,
        chroma_fraction: chroma
      };
    }
  }

  if (nameVector?.length) draft.name_embedding = Array.from(nameVector);
  if (descriptionVector?.length) {
    draft.description_embedding = Array.from(descriptionVector);
  }

  if (
    !draft.image_embedding &&
    !draft.name_embedding &&
    !draft.description_embedding
  ) {
    return;
  }

  const key = `${kind}:${numericId}`;
  if (!featureDrafts.has(key) && featureDrafts.size >= FEATURE_DRAFT_LIMIT) {
    return;
  }
  featureDrafts.set(key, {...featureDrafts.get(key), ...draft});
}

async function flushFeatureDrafts() {
  const drafts = Array.from(featureDrafts.values());
  featureDrafts.clear();
  if (!drafts.length) {
    return { saved: 0, rejected: [], attempted: 0 };
  }

  let saved = 0;
  let attempted = 0;
  const rejected = [];

  for (let i = 0; i < drafts.length; i += 8) {
    const batch = drafts.slice(i, i + 8);
    attempted += batch.length;

    try {
      const response = await fetch("/api/features", {
        method: "POST",
        signal: AbortSignal.timeout(13000),
        headers: {
          "Content-Type": "application/json",
          "X-CSRF-Token": csrfToken()
        },
        body: JSON.stringify({ items: batch })
      });
      const body = await response.json().catch(() => ({}));

      if (!response.ok) {
        if (Array.isArray(body.rejected)) rejected.push(...body.rejected);
        else rejected.push(`http_${response.status}`);
        continue;
      }

      saved += Number(body.saved) || 0;
      if (Array.isArray(body.rejected)) rejected.push(...body.rejected);
    } catch (error) {
      console.warn("特征缓存写回失败：", error);
      rejected.push("network");
    }
  }

  return { saved, rejected, attempted };
}

async function scoreCandidate(query, candidate, models, context = {}) {
  const queryKind = context.queryKind || "lost";
  const candidateKind = context.candidateKind || "found";

  let textScore = null;
  let nameRaw = null;
  let descriptionRaw = null;
  let visualScore = null;
  let visualRaw = null;
  let visualUsed = false;
  let visualDetails = null;
  let semantic = null;
  let queryAnalysis = null;
  let candidateAnalysis = null;
  let textReason = models.text ? "没有可比较的名称或描述" : "文本模型加载失败";
  let visualReason = !query.image_url ? "查询项未提供图片"
    : !candidate.image_url ? "候选未提供图片"
    : !models.image ? "视觉模型加载失败" : "图片特征无有效相似度";

  // Reuse server-side similarity computed from current item embeddings only.
  if (Number.isFinite(candidate.cached_text_score)) {
    textScore = candidate.cached_text_score;
  } else if (models.text) {
    try {
      semantic = await semanticTextScore(
        query,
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
    query.image_url &&
    candidate.image_url
  ) {
    try {
      queryAnalysis = await getImageAnalysis(
        query.image_url,
        models.image
      );

      candidateAnalysis = await getImageAnalysis(
        candidate.image_url,
        models.image
      );

      const visual = compareImageAnalyses(
        queryAnalysis,
        candidateAnalysis,
        query.color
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

  // 只缓存“物品自己的特征”，不保存匹配结果；服务端会校验票据与来源哈希。
  rememberFeatureDraft(
    query,
    queryKind,
    query.feature_ticket,
    queryAnalysis,
    semantic?.nameVectorA,
    semantic?.descriptionVectorA
  );
  rememberFeatureDraft(
    candidate,
    candidateKind,
    candidate.feature_ticket,
    candidateAnalysis,
    semantic?.nameVectorB,
    semantic?.descriptionVectorB
  );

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

    const control = new AbortController();
    const deadline = setTimeout(() => control.abort(), 34000);
    try {
      const response = await fetch(button.dataset.apiUrl, {
        signal:control.signal,headers:{Accept:"application/json"}
      });
      const body = await response.json().catch(()=>({}));
      if (response.ok) payload = body;
      else lastApiError = new Error(body.error || "候选请求未完成，请重试");
    } catch (error) {
      lastApiError = new Error(error.name==="AbortError" ? "候选查询超时，请稍后重试" : "网络不可用，请检查连接后重试");
    } finally {
      clearTimeout(deadline);
    }

    if (!payload) {
      throw lastApiError || new Error("候选请求失败");
    }

    const query = payload.query || payload.lost || payload.found;
    const queryKind = payload.query_kind || (payload.lost ? "lost" : "found");
    const candidateKind =
      payload.candidate_kind || (queryKind === "lost" ? "found" : "lost");

    if (!query) {
      throw new Error("候选响应缺少查询物品信息");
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

    const needsText = payload.candidates.some(c => !Number.isFinite(c.cached_text_score));
    const needsImage = query.image_url && payload.candidates.some(c => c.image_url);
    const [imageResult, textResult] =
      await Promise.allSettled([
        needsImage ? getImagePipeline() : null,
        needsText ? getTextPipeline() : null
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

    if (!models.image && !models.text &&
        !payload.candidates.some(c => Number.isFinite(c.cached_text_score))) {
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
          query,
          payload.candidates[i],
          models,
          {
            queryKind,
            candidateKind
          }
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

    if (payload.event_token && ranked.some(x=>x.text_score!==null || x.visual_score!==null)) {
      sendEvent(payload.event_token).catch(()=>console.warn("本次匹配未计入统计"));
    }
    // Cache writes after ranking must not block the next interaction.
    const cacheNote = document.createElement("p");
    cacheNote.className="ai-match-note";
    container.append(cacheNote);
    if (!payload.feature_cache?.writable) featureDrafts.clear();
    flushFeatureDrafts().then(r=>{
      if(r.attempted) cacheNote.textContent = r.saved===r.attempted
        ? "本次已保存 "+r.saved+" 条物品特征"
        : "部分特征未能保存，不影响本次结果。";
    });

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
    const retry=document.createElement("button");
    retry.type="button";
    retry.className="btn btn-secondary btn-small";
    retry.textContent="重新匹配";
    retry.onclick=()=>button.click();
    container.append(retry);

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
