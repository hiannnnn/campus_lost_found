# 拾物有智 · 多模态 AI 校园失物招领平台

把校园里的失物与招领信息汇集到同一平台，用**照片 + 文字 + 物品属性**自动完成匹配，帮助失主和拾获者更快建立联系，并通过管理码与认领核验让交还过程可追溯。

- 在线演示：<https://campus-lost-found-0v2x.onrender.com/>
- 演示视频：<https://www.bilibili.com/video/BV1HwSnzKE5V/>
- 代码仓库：<https://github.com/hiannnnn/campus_lost_found>

> 演示环境部署在 Render 免费档，长时间无访问后会休眠，**首次打开可能需要等待约 30–60 秒冷启动**，属于正常现象。

---

## 一、项目简介

传统失物招领依赖人工浏览群消息和表格，存在三个问题：信息分散、文字描述不一致、仅凭图片或仅凭文字都难以匹配。

「拾物有智」将发布、检索、智能匹配、留言沟通、认领核验和后台管理整合为一条完整闭环：

1. 拾获者 / 失主用一句话或几张照片发布信息，系统辅助提取物品特征；
2. 平台结合文本、结构化属性与图像特征进行双向检索与排序；
3. 双方通过留言沟通，并使用管理码、认领申请和管理员核验完成交还。

---

## 二、核心功能

- **失物 / 招领发布**：支持图文发布、编辑、列表筛选、关键词搜索与详情浏览。
- **AI 发布辅助**：根据照片和描述自动建议物品名称、分类与结构化特征，减少手动填写。
- **双向智能匹配**：
  - 失物找招领、招领找失主两个方向；
  - 文本语义、物品属性、图像外观多路特征融合排序；
  - 返回候选及各特征是否参与打分，匹配依据可解释。
- **认领与核验**：认领申请、留言沟通、管理码查询、管理员审核与状态流转，保护联系方式不被无关候选获取。
- **管理后台**：管理员登录、帖子管理、认领记录核验、数据洞察页面。
- **测试页访问控制**：`/ai-test`、`/ai-match-test` 等实验页面默认关闭，仅管理员登录或显式设置 `ENABLE_TEST_PAGES=1` 时可访问。

---

## 三、AI 技术方案

### 1. 在线匹配：浏览器端推理

在线匹配模型直接在**用户浏览器**中通过 Transformers.js / ONNX Runtime Web 运行，不占用 Flask 服务的计算资源：

- **图像特征**：DINOv2 局部块级匹配为主，结合颜色直方图等视觉线索；
- **文本特征**：多语言 `paraphrase-multilingual-MiniLM-L12-v2` 语义向量；
- **结构化属性**：分类、颜色、地点、时间等字段匹配；
- **融合排序**：多路分数加权融合，并对低置信度视觉信号做降权 / 重归一化，避免单一模态异常拉低整体结果；
- **特征缓存**：复用已计算的图文特征，仅对新增或变化内容补算，降低重复推理开销。

首次点击匹配时需要从模型源下载权重，等待时间可能较长；模型缓存后再次使用会明显加快。

### 2. 离线实验与评测

`matching_experiment*.py`、`m3e_lite.py` 等脚本用于离线召回、重排与融合策略对比。需要注意：**离线实验中的模型组合（如 MiniLM 召回 + M3E 重排）与浏览器端在线推理方案并不完全相同**，评测结论仅对应相应数据集与快照。

### 3. 评测结果（离线口径）

在 **PODS 双向离线测试集**（621 条记录快照、280 条有答案查询，其中 224 条为“失物找招领”、56 条为“招领找失主”）上：

| 指标 | 本方案 | H 基线（MiniLM 召回 + M3E 重排） | 提升 |
| --- | ---: | ---: | ---: |
| 首位命中率 | **70.36%（197/280）** | 66.79%（187/280） | +3.57 pp |
| 前五命中率 | **96.43%（270/280）** | 95.36%（267/280） | +1.07 pp |

说明：以上为固定快照上的离线评测，**尚未在全库数据上重测**；融合分数是排序用的相似度得分，不是“两件物品为同一物品”的概率。

---

## 四、技术栈

| 层级 | 技术 |
| --- | --- |
| 后端 | Python、Flask、Gunicorn |
| 数据库 / 存储 | Supabase（PostgreSQL、对象存储） |
| 前端 | Jinja2 模板、原生 JavaScript、CSS |
| 浏览器端 AI | Transformers.js、ONNX Runtime Web、DINOv2、多语言 MiniLM |
| 离线实验 | Python 数据处理与向量检索脚本（openpyxl、Pillow、NumPy 等） |
| 部署 | Render（Web Service + Procfile） |

---

## 五、目录结构

若克隆后代码位于仓库的 `campus_lost_found/` 子目录中，进入该目录即可看到下列文件：

```text
.
├── app.py                     # Flask 主应用：路由、匹配融合、认领与管理后台
├── campus_service.py          # 校园业务与数据访问封装
├── publish_assistant.py       # AI 发布辅助：特征提取与填表建议
├── m3e_lite.py                # 文本向量相关轻量封装
├── matching_experiment*.py    # 离线匹配 / 融合实验脚本
├── import_to_supabase.py      # 数据导入脚本
├── templates/                 # Jinja2 页面（发布、列表、详情、匹配、管理等）
├── static/js/                 # 浏览器端 AI 匹配、发布辅助等脚本
├── sql/                       # 数据库脚本
├── scripts/、tools/           # 运维与辅助工具
├── requirements.txt
├── Procfile                   # Render / Gunicorn 启动命令
├── .env.example               # 环境变量示例（不含真实密钥）
└── SECURITY.md                # 安全说明与密钥轮换指引
```

---

## 六、本地运行

### 1. 环境要求

- Python 3.10 及以上（建议 3.11）
- 可访问 Supabase 项目；浏览器端匹配需能加载模型文件与公开图片 URL

### 2. 获取代码并安装依赖

```bash
git clone https://github.com/hiannnnn/campus_lost_found.git
cd campus_lost_found
# 若实际代码在下一层 campus_lost_found/ 目录，则继续：
# cd campus_lost_found

python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. 配置环境变量

不要把真实密钥写进项目目录或提交到 Git。参考 `.env.example`，在项目外创建私有环境文件：

- Windows：`C:\Users\<你的用户名>\.campus_lost_found.env`
- macOS / Linux：`~/.campus_lost_found.env`

也可以通过环境变量 `LOST_FOUND_ENV_FILE` 指定该文件的位置。

最小配置如下：

```env
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_KEY=your-service-role-key
SUPABASE_BUCKET=uploads

SECRET_KEY=replace-with-64-hex-random
ADMIN_USERNAME=admin
ADMIN_PASSWORD_HASH=scrypt:replace-with-generated-hash

SESSION_COOKIE_SECURE=0
ENABLE_TEST_PAGES=0
```

生成随机密钥与管理员密码哈希：

```bash
python -c "import secrets; print(secrets.token_hex(32))"
python -c "from werkzeug.security import generate_password_hash; print(generate_password_hash('你的强密码', method='scrypt'))"
```

### 4. 启动

```bash
python app.py
```

本地默认监听 `http://127.0.0.1:5000`。如需局域网访问，可显式设置 `HOST=0.0.0.0`（请自行评估网络风险）。

---

## 七、部署到 Render

仓库已提供 `Procfile`，Render 通常会自动识别；也可手动填写：

- Build Command：`pip install -r requirements.txt`
- Start Command：

```bash
gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 180
```

在 Render 环境变量中配置与 `.env.example` 相同的键，并将 `SESSION_COOKIE_SECURE` 设为 `1`。

免费档实例长时间无流量会休眠，唤醒可能需要 30–60 秒甚至更久；演示或答辩前建议提前访问预热，并准备演示视频作为兜底。业务数据与图片保存在 Supabase，不依赖实例本地磁盘。

---

## 八、安全说明

- 严禁将 `.env`、Supabase `service_role` 密钥、`lost_found.db`、`items.xlsx` 等敏感文件提交到仓库。
- 所有 POST 表单启用 CSRF 校验，管理员退出仅接受 POST 请求。
- 管理员没有默认密码，需通过 `ADMIN_USERNAME` 与 `ADMIN_PASSWORD_HASH` 初始化；生产环境不建议使用明文 `ADMIN_PASSWORD`。
- `/ai-test`、`/ai-match-test` 等测试页面默认返回 404，仅管理员登录或 `ENABLE_TEST_PAGES=1` 时开放。
- 浏览器端仅访问公开图片 URL；高权限密钥只在服务端使用，不会写入前端代码。
- 若旧提交、压缩包或备份中曾经泄露过密钥，仅删除当前文件并不足以消除历史记录，**应先在 Supabase 控制台轮换密钥，再清理或重建 Git 历史**。详见 `SECURITY.md`。

---

## 九、数据与素材致谢

- 评测与演示数据包含项目自建数据及公开数据集；其中物品照片参考了 ORBIT 数据集（Massiceti et al., 2021，CC BY 4.0）。
- 平台中的相似度分数仅用于候选排序，不代表身份认定结论；认领交还请以管理码、联系方式核对和管理员核验为准。
