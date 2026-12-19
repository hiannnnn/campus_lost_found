import { createModelFetch } from "./model-download.js";

const TRANSFORMERS_URL =
  "https://unpkg.com/@huggingface/transformers@4.3.1";

let activeStatus = null;
let transformersPromise = null;

// 只有真正需要补算特征时才加载 Transformers.js；缓存命中时连库都不下载。
async function loadTransformers() {
  if (!transformersPromise) {
    transformersPromise = import(TRANSFORMERS_URL)
      .then(mod => {
        const { env } = mod;
        env.remoteHost = `${window.location.origin}/model-proxy/`;
        env.useBrowserCache = true;
        env.allowLocalModels = false;
        env.fetch = createModelFetch(
          env.fetch || window.fetch.bind(window),
          {
            origin: window.location.origin,
            onProgress: ({ url, loaded, total }) => {
              if (!activeStatus) return;
              const label = url.includes("paraphrase-multilingual")
                ? "文本"
                : "视觉";
              activeStatus.textContent =
                "正在准备" + label + "比对 " +
                Math.floor(loaded / total * 100) + "%……";
            }
          }
        );
        return mod;
      })
      .catch(error => {
        transformersPromise = null;
        throw error;
      });
  }
  return transformersPromise;
}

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

// B* 可选路径：标准中心裁剪（短边 256→中心 224）的 DINOv2 全局 CLS，
// 与 adaptive_v1 的 std 特征口径一致；默认 v4 不启用。
const STD_MODEL_VERSION = "dinov2-small-std256c224+v1";
const B_STAR_LAMBDA = 0.5;
const B_STAR_B = 10.2168956;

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
  fetching: "正在查找相似物品…",
  noCandidates: "暂时没有相似物品，稍后可以再试。"
};

async function getImagePipeline() {
  if (!imagePipelinePromise) {
    imagePipelinePromise = loadTransformers()
      .then(({ pipeline }) =>
        pipeline(
          "image-feature-extraction",
          IMAGE_MODEL,
          { device: "wasm", dtype: "q8" }
        )
      )
      .catch(error => {
        imagePipelinePromise = null;
        throw error;
      });
  }

  return imagePipelinePromise;
}

async function getTextPipeline() {
  if (!textPipelinePromise) {
    textPipelinePromise = loadTransformers()
      .then(({ pipeline }) =>
        pipeline(
          "feature-extraction",
          TEXT_MODEL,
          { device: "wasm", dtype: "q8" }
        )
      )
      .catch(error => {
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

function imageToDataUrl(image) {
  const width = image.naturalWidth || image.width;
  const height = image.naturalHeight || image.height;
  if (!width || !height) throw new Error("图片尺寸无效。");
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  canvas.getContext("2d").drawImage(image, 0, 0, width, height);
  return canvas.toDataURL("image/jpeg", 0.95);
}

async function getImageAnalysis(url, extractor, view = "lb") {
  if (!url) return null;

  const cacheKey = `${view}:${url}`;
  if (imageAnalysisCache.has(cacheKey)) {
    return imageAnalysisCache.get(cacheKey);
  }

  const image = await loadImageElement(url);
  // lb：完整图补边 256 画布；std：原图直接交给 DINOv2 处理器做短边 256 中心裁剪 224。
  const isStd = view === "std";
  const canvas = isStd ? null : buildLetterboxCanvas(image);
  const dataUrl = isStd
    ? imageToDataUrl(image)
    : canvas.toDataURL("image/jpeg", 0.92);
  const output = await extractor(dataUrl);
  const feature = imageOutputToFeature(output);
  const analysis = {
    cls: feature.cls,
    patches: isStd ? null : feature.patches,
    patchCount: isStd ? 0 : feature.patchCount,
    hiddenSize: feature.hiddenSize,
    color: isStd ? null : imageColorStats(canvas)
  };

  if (imageAnalysisCache.size >= IMAGE_CACHE_LIMIT) {
    const oldest = imageAnalysisCache.keys().next().value;
    imageAnalysisCache.delete(oldest);
  }

  imageAnalysisCache.set(cacheKey, analysis);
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

// 第二阶段 B 方案：线上统一只比较完整图 DINOv2 全局 CLS，不混颜色、不做局部 patch。
// 与后端 _vision_similarity（0.20–0.85 线性映射）保持一致；0.00 是有效分数。
function compareGlobalVision(lostAnalysis, foundAnalysis) {
  const clsCosine = cosine(
    lostAnalysis.cls,
    foundAnalysis.cls
  );
  const globalScore = scaleSimilarity(
    clsCosine,
    VISION_LOW,
    VISION_HIGH
  );

  return {
    cls: clsCosine,
    raw: clsCosine,
    localRaw: null,
    localScore: null,
    topMean: null,
    matchRate: null,
    colorRaw: null,
    colorUsed: false,
    colorScore: null,
    mode: "global",
    confidence: "medium",
    usable: globalScore !== null,
    score: globalScore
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
  visualUsable = true,
  options = {}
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

  let base = components.reduce(
    (sum, item) => sum + item[0] * item[1],
    0
  ) / weightSum;

  if (options.bstar) {
    // M2：查询侧可比较但候选缺失的通道权重（0.4/0.3/0.3），对高分段收缩。
    const total = ATTRIBUTE_WEIGHT + TEXT_WEIGHT +
      (options.queryHasImage ? VISION_WEIGHT : 0);
    const missing =
      (Number.isFinite(attributeScore) ? 0 : ATTRIBUTE_WEIGHT) +
      (Number.isFinite(textScore) ? 0 : TEXT_WEIGHT) +
      (options.queryHasImage && !(visualUsable && Number.isFinite(visualScore))
        ? VISION_WEIGHT
        : 0);
    const missingWeight = total > 0 ? missing / total : 0;
    if (missingWeight > 0) {
      const bConst = Number.isFinite(Number(options.bConst)) && options.bConst !== null
        ? Number(options.bConst) : B_STAR_B;
      base = base - B_STAR_LAMBDA * missingWeight *
        Math.max(0, base - bConst);
    }
  }

  return {
    base,
    final: Math.max(
      0,
      Math.min(100, base - (Number(penalty) || 0))
    )
  };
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
  if (!response.event_token || !response.can_feedback) return;
  const box = document.createElement("div");
  box.className = "svc-vote";
  const status = document.createElement("small");
  status.setAttribute("role","status");
  status.textContent = "这两条记录是同一件物品吗？";
  box.append(status);
  card.append(box);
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

const CONFIDENCE_MIN_SCORE = 70;
const CONFIDENCE_MIN_GAP = 10;
const CONFIDENCE_VISUAL_MIN = 70;
const CONFIDENCE_TEXT_MIN = 70;
const CONFIDENCE_ATTRIBUTE_MIN = 80;

function hasTypeConflict(candidate) {
  return (candidate?.penalty_reasons || []).some(reason =>
    String(reason).includes("类型冲突")
  );
}

// 与后端 _confidence_for_ranked 同一套阈值；服务端 pending 时由前端补算。
function computeConfidence(ranked) {
  if (!ranked.length) {
    return {
      level: "none",
      label: "暂无可用候选",
      reason: "当前没有符合条件且未被认领/找回的候选物品。"
    };
  }

  const top1 = ranked[0];
  const top2 = ranked.length > 1 ? ranked[1] : null;
  const score1 = Number(top1.fused_score) || 0;
  const score2 = top2 ? Number(top2.fused_score) || 0 : null;
  const gap = score2 !== null
    ? Math.round((score1 - score2) * 100) / 100
    : null;
  const visualOk = Boolean(top1.visual_used) &&
    top1.visual_score !== null &&
    top1.visual_score !== undefined &&
    Number(top1.visual_score) >= CONFIDENCE_VISUAL_MIN;
  const textOk = top1.text_score !== null &&
    top1.text_score !== undefined &&
    Number(top1.text_score) >= CONFIDENCE_TEXT_MIN;
  const attrOk = top1.attribute_score !== null &&
    top1.attribute_score !== undefined &&
    Number(top1.attribute_score) >= CONFIDENCE_ATTRIBUTE_MIN;
  const typeConflict = hasTypeConflict(top1);

  let level;
  let label;
  let reason;
  const clean = !typeConflict && !Number(top1.conflict_penalty || 0) && !top1.penalty_reasons?.length;
  const corroborated =
    (visualOk && top1.text_score >= 35) ||
    (top1.visual_used && top1.visual_score >= 35 && top1.text_score >= 85) ||
    (top1.visual_mode === "missing_image" && top1.text_score >= 90 && top1.attribute_score >= 90);
  if (gap !== null && gap >= CONFIDENCE_MIN_GAP &&
      score1 >= CONFIDENCE_MIN_SCORE && clean && corroborated) {
    level = "high";
    label = "较可信的候选";
    reason = "多项证据一致，且第一名明显领先。请继续核对物品细节。";
  } else if (
    score1 >= 45 &&
    !typeConflict &&
    (visualOk || textOk || attrOk)
  ) {
    level = "medium";
    label = "供核对的候选";
    reason = "有一定证据，但分数或领先幅度有限，建议核对图片与描述后再联系。";
  } else {
    level = "low";
    label = "证据不足，仅供参考";
    reason = "候选分数偏低、证据不足或存在类型冲突，暂不建议直接认定。";
  }

  if (!top2) reason = "只有一个候选，无法比较领先幅度。请核对细节后再联系。";
  return {
    level,
    label,
    reason,
    top1: {
      id: top1.id,
      item_name: top1.item_name,
      fused_score: Math.round(score1 * 100) / 100
    },
    top2: top2
      ? {
          id: top2.id,
          item_name: top2.item_name,
          fused_score: Math.round(score2 * 100) / 100
        }
      : null,
    gap,
    visual_ok: visualOk,
    text_ok: textOk,
    attribute_ok: attrOk,
    type_conflict: typeConflict
  };
}

function renderResults(container, ranked, response) {
  const content = document.createDocumentFragment();
  if (!ranked.length) {
    const empty = document.createElement("p");
    empty.className = "leads-empty";
    empty.textContent = zh.noCandidates;
    container.replaceChildren(empty);
    return;
  }

  // 仅展示核对提示和物品信息，评分、缓存与排序细节留在算法内部。
  const {level, label} = computeConfidence(ranked);
  const banner = document.createElement("div");
  banner.className = "confidence-banner " + level;
  const title = document.createElement("strong");
  title.textContent = level === "low" ? label :
    (level === "high" ? "发现相似物品" : "有线索可核对");
  const tip = document.createElement("span");
  tip.textContent = "请核对外观、地点和时间后再联系。";
  banner.append(title, tip);
  content.append(banner);

  const list = document.createElement("div");
  list.className = "candidates";
  const template = document.getElementById("match-card-template");
  let shown = 0;
  function appendNext(count) {
    for (const item of ranked.slice(shown, shown + count)) {
      const card = template.content.firstElementChild.cloneNode(true);
      const link = card.querySelector(".candidate");
      link.href = item.detail_url;
      link.querySelector("b").textContent = item.item_name || "未命名物品";
      link.querySelector(".lead-place").textContent = item.location || "地点待确认";
      link.querySelector(".lead-date").textContent = item.event_date || "日期待确认";
      if (item.image_url) {
        const image = new Image();
        image.alt = "";
        image.loading = "lazy";
        image.decoding = "async";
        image.src = item.image_url;
        link.querySelector(".photo").append(image);
      }
      addVote(card, response, item);
      list.append(card);
      shown++;
    }
  }
  appendNext(3);
  content.append(list);
  if (ranked.length > shown) {
    const more = document.createElement("button");
    more.type = "button";
    more.className = "btn btn-secondary btn-small ai-more-btn";
    more.textContent = "查看更多线索";
    more.onclick = () => {
      const start = shown;
      appendNext(6);
      list.children[start].querySelector("a").focus({preventScroll:true});
      if (shown === ranked.length) more.remove();
    };
    content.append(more);
  }
  if (response.event_token && !response.can_feedback) {
    const verify = document.createElement("a");
    verify.className = "lead-verify";
    verify.href = "/manage?" + new URLSearchParams({
      kind: response.query_kind, item_id: response.query.id
    });
    verify.textContent = "验证我的发布后，可反馈匹配是否准确";
    content.append(verify);
  }
  container.replaceChildren(content);
}

function rememberFeatureDraft(
  item,
  kind,
  ticket,
  analysis,
  nameVector,
  descriptionVector,
  options = {}
) {
  if (!item || !kind || !ticket || !item.id) return;
  const view = options.view === "std" ? "std" : "lb";
  const visualCached = Number.isFinite(item.cached_visual_score);
  const needsText = !item.text_cached;
  // image_cached 只在当前特征行确有图片向量时为 true；缓存视觉分缺失可能
  // 只是查询项缺图，不代表候选需要重复写回。
  const imageCached = view === "std"
    ? Boolean(item.image_std_cached)
    : Boolean(item.image_cached);
  const needsImage = Boolean(item.image_url) && !imageCached;
  if (!needsText && !needsImage) return;
  if (visualCached || !needsImage) analysis = null;
  if (!needsText) {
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

  if (view === "std" && analysis?.cls?.length) {
    draft.image_embedding_std = Array.from(analysis.cls);
    draft.std_model_version = STD_MODEL_VERSION;
  } else if (analysis?.cls?.length) {
    draft.image_embedding = Array.from(analysis.cls);
  }

  if (view === "lb" && analysis?.color) {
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
    !draft.image_embedding_std &&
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
        signal: AbortSignal.timeout(30000),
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
  const rankMode = context.rankMode || "v4";
  const isBStar = rankMode === "bstar" || rankMode === "h";
  const view = isBStar ? "std" : "lb";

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
  } else if (
    isBStar &&
    candidate.text_used === true &&
    Number.isFinite(candidate.text_score)
  ) {
    textScore = candidate.text_score;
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

  // 视觉：B 方案优先复用服务端全局 CLS 缓存分；0.00 也是有效缓存分。
  if (
    candidate.visual_mode === "cached" &&
    Number.isFinite(candidate.cached_visual_score)
  ) {
    visualScore = candidate.cached_visual_score;
    visualRaw = Number.isFinite(candidate.cached_visual_raw)
      ? candidate.cached_visual_raw
      : null;
    visualUsed = true;
    visualDetails = {
      mode: "cached",
      localRaw: null,
      topMean: null,
      matchRate: null,
      colorCos: null,
      colorUsed: false,
      cls: visualRaw,
      confidence: "cached"
    };
  } else if (candidate.visual_mode === "missing_image") {
    visualReason = !query.image_url ? "查询项未提供图片" : "候选未提供图片";
  } else if (
    models.image &&
    query.image_url &&
    candidate.image_url
  ) {
    try {
      queryAnalysis = await getImageAnalysis(
        query.image_url,
        models.image,
        view
      );

      candidateAnalysis = await getImageAnalysis(
        candidate.image_url,
        models.image,
        view
      );

      const visual = compareGlobalVision(
        queryAnalysis,
        candidateAnalysis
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
    semantic?.descriptionVectorA,
    { view }
  );
  rememberFeatureDraft(
    candidate,
    candidateKind,
    candidate.feature_ticket,
    candidateAnalysis,
    semantic?.nameVectorB,
    semantic?.descriptionVectorB,
    { view }
  );

  const fused = fuse(
    candidate.attribute_score,
    textScore,
    visualScore,
    candidate.conflict_penalty,
    visualUsed,
    {
      bstar: isBStar,
      bConst: rankMode === "h" ? 13.0572 : 10.2168956,
      queryHasImage: Boolean(query.image_url)
    }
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
    visual_mode: visualDetails
      ? visualDetails.mode
      : (candidate.visual_mode || null),
    visual_confidence: visualDetails ? visualDetails.confidence : null,
    base_fused_score: fused.base,
    fused_score: Number(fused.final.toFixed(2))
  };
}

function candidateNeedsImage(query, candidate) {
  if (
    candidate.visual_mode === "cached" ||
    candidate.visual_mode === "missing_image"
  ) {
    return false;
  }
  if (candidate.visual_mode === "needs_image") return true;
  return Boolean(
    query.image_url &&
    candidate.image_url &&
    !Number.isFinite(candidate.cached_visual_score)
  );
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

  container.setAttribute("aria-busy", "true");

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

    if (payload.feature_cache?.read_failed && payload.candidates?.length) {
      throw new Error("AI 特征读取暂时失败，请稍后重试");
    }
    let query = payload.query || payload.lost || payload.found;
    let queryKind = payload.query_kind || (payload.lost ? "lost" : "found");
    let candidateKind =
      payload.candidate_kind || (queryKind === "lost" ? "found" : "lost");
    let rankMode = payload.rank_mode || "v4";
    let isBStar = rankMode === "bstar" || rankMode === "h";
    let view = isBStar ? "std" : "lb";

    if (!query) {
      throw new Error("候选响应缺少查询物品信息");
    }

    if (!Array.isArray(payload.candidates)) {
      throw new Error("候选数据不完整，请重试");
    }
    if (!payload.candidates.length) {
      renderResults(container, [], payload);

      if (status) status.textContent = "";
      button.querySelector("span").textContent = "重新匹配";

      return;
    }

    // 查询项缺图片向量、但候选已有缓存时：只补查询项，保存后重取候选结果，
    // 避免为了补一张查询图而重新推理全部候选图片。
    const queryVisualCached = isBStar
      ? query.image_std_cached === true
      : query.image_cached === true;
    const anyCandidateVisual = payload.candidates.some(candidate =>
      isBStar
        ? candidate.image_std_cached === true
        : candidate.image_cached === true
    );
    if (query.image_url && !queryVisualCached && anyCandidateVisual) {
      try {
        if (status) status.textContent = "正在识别照片…";
        const imageModel = await getImagePipeline();
        const queryAnalysis = await getImageAnalysis(
          query.image_url,
          imageModel,
          view
        );
        rememberFeatureDraft(
          query,
          queryKind,
          query.feature_ticket,
          queryAnalysis,
          null,
          null,
          { view }
        );
        const flushed = await flushFeatureDrafts();
        if (flushed.saved > 0) {
          if (status) status.textContent = "正在查找相似物品…";
          const refreshed = await fetch(button.dataset.apiUrl, {
            headers: { Accept: "application/json" },
            signal: AbortSignal.timeout(34000)
          });
          const refreshedBody = await refreshed.json().catch(() => ({}));
          if (
            refreshed.ok &&
            !refreshedBody?.feature_cache?.read_failed &&
            refreshedBody?.query &&
            refreshedBody?.candidates?.length
          ) {
            payload = refreshedBody;
            query = payload.query || payload.lost || payload.found;
            queryKind = payload.query_kind || (payload.lost ? "lost" : "found");
            candidateKind = payload.candidate_kind ||
              (queryKind === "lost" ? "found" : "lost");
            rankMode = payload.rank_mode || "v4";
            isBStar = rankMode === "bstar" || rankMode === "h";
            view = isBStar ? "std" : "lb";
          }
        }
      } catch (error) {
        console.warn("查询项视觉特征补算失败，回退到逐项补算：", error);
      }
    }

    const needsText = payload.candidates.some(c => !Number.isFinite(c.cached_text_score));
    const needsImage = payload.candidates.some(c => candidateNeedsImage(query, c));
    const hasCachedChannel = payload.candidates.some(
      c => Number.isFinite(c.cached_text_score) ||
        Number.isFinite(c.cached_visual_score) ||
        c.visual_mode === "cached"
    );
    if (status) {
      status.textContent = needsText || needsImage
        ? "正在准备比对…"
        : "正在比对…";
    }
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

    if (!models.image && !models.text && !hasCachedChannel) {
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
          `正在比对 ${i + 1} / ${payload.candidates.length}……`;
      }

      ranked.push(
        await scoreCandidate(
          query,
          payload.candidates[i],
          models,
          {
            queryKind,
            candidateKind,
            rankMode
          }
        )
      );
    }

    // 按融合分数从高到低排序
    ranked.sort(
      (a, b) =>
        b.fused_score - a.fused_score ||
        b.rule_score - a.rule_score ||
        (String(a.id) < String(b.id) ? -1 : String(a.id) > String(b.id) ? 1 : 0)
    );

    renderResults(container, ranked, payload);

    if (payload.event_token && ranked.some(x=>x.text_score!==null || x.visual_score!==null)) {
      sendEvent(payload.event_token).catch(()=>console.warn("本次匹配未计入统计"));
    }
    // 保留异步回写，完成后不再追加第二份技术报告。
    if (!payload.feature_cache?.writable) featureDrafts.clear();
    flushFeatureDrafts().catch(error => console.warn("特征保存失败", error));
    if (status) {
      status.textContent = loadErrors.length ? "部分信息无法比对，请仔细核对。" : "";
    }
    button.querySelector("span").textContent = "重新匹配";
  } catch (error) {
    console.error("AI 匹配失败", error);
    // 失败时保留当前可查看的线索，原按钮仍可重试。
    if (status) status.textContent = "暂时无法匹配，请稍后重试。";
    button.querySelector("span").textContent = "重试匹配";
  } finally {
    activeStatus = null;
    container.removeAttribute("aria-busy");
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
