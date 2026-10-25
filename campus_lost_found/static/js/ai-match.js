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

let imagePipelinePromise = null;
let textPipelinePromise = null;
let busy = false;

const imageVectorCache = new Map();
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

function imageOutputToVector(output) {
  const dims = output?.dims;
  const data = output?.data;

  if (!dims || !data || data.length === 0) {
    throw new Error("图片模型没有返回有效特征。");
  }

  // 预期形状：[1, token 数量, 特征维度]
  if (dims.length === 3 && dims[0] === 1) {
    const hiddenSize = dims[2];

    // 使用第一个 CLS token
    return Array.from(data.slice(0, hiddenSize));
  }

  // 某些模型输出为单个全局向量
  if (dims.length === 2 && dims[0] === 1) {
    return Array.from(data);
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

async function getImageVector(url, extractor) {
  if (!url) return null;

  if (imageVectorCache.has(url)) {
    return imageVectorCache.get(url);
  }

  const output = await extractor(url);
  const vector = imageOutputToVector(output);

  imageVectorCache.set(url, vector);

  return vector;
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
  penalty
) {
  const components = [
    [ATTRIBUTE_WEIGHT, attributeScore],
    [TEXT_WEIGHT, textScore],
    [VISION_WEIGHT, visualScore]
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
    "分数是实验性排序指标，不是物品相同的概率。";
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
        : candidate.visual_score.toFixed(2)
    );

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
      const lostVector = await getImageVector(
        lost.image_url,
        models.image
      );

      const foundVector = await getImageVector(
        candidate.image_url,
        models.image
      );

      visualRaw = cosine(lostVector, foundVector);

      visualScore = scaleSimilarity(
        visualRaw,
        VISION_LOW,
        VISION_HIGH
      );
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
    candidate.conflict_penalty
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
    const response = await fetch(
      button.dataset.apiUrl,
      {
        headers: {
          Accept: "application/json"
        }
      }
    );

    const payload = await response.json();

    if (!response.ok) {
      throw new Error(
        payload.error ||
        ("候选请求失败：" + response.status)
      );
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
        `图片：${visualCount}/${ranked.length}）` +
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
