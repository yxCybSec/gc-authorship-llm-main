# 🚀 代码运行指南

## 📋 目录

- [前置要求](#前置要求)
- [快速开始](#快速开始)
- [详细配置](#详细配置)
- [运行脚本](#运行脚本)
- [常见问题](#常见问题)
- [结果解读](#结果解读)

---

## 📋 前置要求

### 1. Python 环境
- **Python 3.8+**（推荐 3.9 或 3.10）
- 已安装 pip

### 2. 依赖安装

在项目根目录运行：

```bash
pip install -r requirements.txt
```

如果遇到网络问题，可以使用国内镜像：

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 3. GPU要求（仅本地LLM需要）

如果运行 Mistral 或 Llama 脚本：
- **Mistral-7B**：需要 16GB+ GPU 显存
- **Llama-2-70B**：需要 40GB+ GPU 显存
- 已安装 CUDA 和 cuDNN

---

## 🚀 快速开始

### 步骤1：配置API密钥

打开 `code/config.py` 文件，配置以下内容：

#### 对于GPT脚本（推荐新手）

```python
SILICONFLOW_CONFIG = {
    "api_key": "你的硅基流动 API Key",
    "api_base": "https://api.siliconflow.cn/v1",
    "model_name_map": {
        "gpt-4-turbo": "Qwen3-235B-A22B",      # 可按需替换为控制台中的实际模型
        "gpt-35-1106": "Qwen2.5-72B-Instruct"
    }
}
```

**如何获取**：
1. 登录 [硅基流动控制台](https://cloud.siliconflow.cn/)
2. 进入 **API Key** 页面创建密钥
3. 在 **模型列表** 中查看支持的模型 ID
4. 将希望使用的模型填入 `model_name_map`

#### 对于本地LLM脚本

```python
HUGGINGFACE_CONFIG = {
    "token": "你的HuggingFace token"
}
```

**如何获取**：
1. 访问 [HuggingFace](https://huggingface.co/)
2. 登录/注册账号
3. 进入 Settings → Access Tokens
4. 创建新的 token 并复制

### 步骤2：验证配置

```bash
cd code
python config.py
```

如果看到 `[OK] 所有配置已正确设置！`，说明配置正确。

### 步骤3：运行脚本

#### 使用GPT模型（推荐，无需GPU）

**作者归属任务**：
```bash
cd code
python github_attribution_gpt.py
```

**作者验证任务**：
```bash
cd code
python github_verify_gpt.py
```

#### 使用本地LLM（需要GPU）

**Mistral模型**：
```bash
cd code
python github_attribution_mistral.py  # 作者归属
python github_verify_mistral.py       # 作者验证
```

**Llama-2-70B模型**：
```bash
cd code
python github_verify_llama2_70b.py
```

---

## ⚙️ 详细配置

### 配置文件说明

所有配置都在 `code/config.py` 文件中：

#### 1. 硅基流动配置

```python
SILICONFLOW_CONFIG = {
    "api_key": "...",           # 硅基流动 API Key
    "api_base": "https://api.siliconflow.cn/v1",
    "model_name_map": {        # 逻辑名称 -> 模型ID
        "gpt-4-turbo": "Qwen3-235B-A22B",
        "gpt-35-1106": "Qwen2.5-72B-Instruct"
    },
    "official_name_map": {     # 用于结果展示的友好名称
        "gpt-4-turbo": "Qwen3-235B-A22B",
        "gpt-35-1106": "Qwen2.5-72B-Instruct"
    },
    "embedding_model": "BAAI/bge-large-en-v1.5"
}
```

**⚠️ 提示**：可以根据控制台中的可用模型自由替换 `model_name_map`，键名保持不变即可与脚本逻辑兼容。

#### 2. HuggingFace 配置

```python
HUGGINGFACE_CONFIG = {
    "token": "...",             # HuggingFace访问令牌
    "model_ids": {
        "mistral": "mistralai/Mistral-7B-Instruct-v0.2",
        "llama2_70b": "TheBloke/Llama-2-70B-chat-GPTQ"
    }
}
```

#### 3. GPU 配置

```python
LOCAL_LLM_CONFIG = {
    "cuda_device": "0",        # GPU设备ID（"0"表示第一块GPU）
    "sampling_params": {
        "temperature": 0.0,    # 温度参数（0.0表示确定性输出）
        "top_p": 1.0,          # 核采样参数
        "max_tokens": 4096     # 最大生成token数
    }
}
```

#### 4. 实验配置

```python
EXPERIMENT_CONFIG = {
    "n_eval": 10,      # 每次评估的样本数量
    "data_size": 30,   # 验证任务的数据集大小
    "reps": 3          # 重复实验次数
}
```

---

## 🎯 运行脚本

### 作者归属任务（Authorship Attribution）

**功能**：判断一段文本的作者是谁（从多个候选作者中选择）

**脚本**：
- `github_attribution_gpt.py` - 使用GPT模型
- `github_attribution_mistral.py` - 使用Mistral模型

**输出**：
- 结果保存在 `llm-aa-res/` 目录
- 控制台显示评估指标（准确率、F1分数等）

**示例输出**：
```
运行 n=10 的实验
============================================================
++++++++++ no_guidance gpt-35-turbo 10 ++++++++++
...
Results for n=10:
   Prompt          Model  Accuracy  Weighted F1  ...
```

### 作者验证任务（Authorship Verification）

**功能**：判断两段文本是否由同一作者撰写

**脚本**：
- `github_verify_gpt.py` - 使用GPT模型
- `github_verify_mistral.py` - 使用Mistral模型
- `github_verify_llama2_70b.py` - 使用Llama-2-70B模型

**输出**：
- 结果保存在 `llm-verify-res/` 目录
- 控制台显示评估指标（准确率、精确率、召回率、F1分数）

---

## 📁 数据文件说明

### 数据文件位置

代码会自动从以下位置查找数据文件（按优先级）：

1. **优先路径**：
   - 作者归属数据：`llm-aa-res/` 目录
   - 作者验证数据：`llm-verify-res/` 目录

2. **备用路径**：
   - `data/` 目录

### 所需数据文件

#### 作者归属任务需要：
- `email_n10_reps3.csv` 或 `blog_n10_reps3.csv`（10个候选作者）
- `email_n20_reps3.csv` 或 `blog_n20_reps3.csv`（20个候选作者）

#### 作者验证任务需要：
- `df_sub_blog_30.csv`
- `df_sub_email_30.csv`

**注意**：如果数据文件不存在，代码会显示警告信息，但会尝试从备用路径加载。

---

## ⚠️ 常见问题

### 1. 导入错误

**错误**：`ModuleNotFoundError: No module named 'config'`

**解决**：确保在 `code/` 目录下运行脚本：
```bash
cd code
python github_attribution_gpt.py
```

### 2. API密钥错误

**错误**：`AuthenticationError` 或 `Invalid API Key`

**解决**：
1. 检查 `config.py` 中的 API 密钥是否正确
2. 确认 `model_name_map` 中的模型 ID 与硅基流动控制台一致
3. 检查 API Key 是否仍在有效期且额度充足

### 3. 模型ID不匹配

**错误**：`NotFound`、`model not exist` 或模型调用失败

**解决**：
1. 登录硅基流动控制台
2. 打开 **模型列表**，复制实际的模型 ID
3. 更新 `config.py` 中 `model_name_map` 的对应值
4. 再次运行 `python config.py` 验证配置

### 4. 数据文件未找到

**错误**：`FileNotFoundError` 或警告信息

**解决**：
1. 确认数据文件存在于 `data/` 或 `llm-aa-res/` / `llm-verify-res/` 目录
2. 检查文件名是否正确
3. 运行 `python config.py` 创建必要的目录

### 5. GPU 相关错误（本地LLM）

**错误**：`CUDA out of memory` 或 `No CUDA devices found`

**解决**：
1. 检查 GPU 是否可用：`nvidia-smi`
2. 如果显存不足，尝试使用更小的模型或减少 batch size
3. 确认 `LOCAL_LLM_CONFIG["cuda_device"]` 设置正确

### 6. HuggingFace 认证错误

**错误**：`401 Client Error: Unauthorized`

**解决**：
1. 检查 `config.py` 中的 HuggingFace token 是否正确
2. 确认 token 有访问所需模型的权限
3. 运行 `huggingface-cli login` 手动登录

---

## 📊 结果解读

### 作者归属任务结果

结果包含以下指标：

- **Accuracy**：准确率（%）
  - 正确预测的样本数 / 总样本数

- **Weighted F1**：加权F1分数（%）
  - 考虑类别不平衡的F1分数

- **Micro F1**：微平均F1分数（%）
  - 所有样本的总体F1分数

- **Macro F1**：宏平均F1分数（%）
  - 各类别F1分数的平均值

- **Unsure**：无法确定答案的数量
  - 模型返回-1或无法解析的答案数量

### 作者验证任务结果

结果包含以下指标：

- **Accuracy**：准确率（%）
  - 正确判断的样本数 / 总样本数

- **Precision**：精确率（%）
  - 预测为同一作者的样本中，真正是同一作者的比例

- **Recall**：召回率（%）
  - 真正是同一作者的样本中，被正确识别的比例

- **F1**：F1分数（%）
  - 精确率和召回率的调和平均数

### 结果文件

结果保存在 `.pkl` 文件中，可以使用 Python 加载：

```python
import pickle

# 加载作者归属结果
with open('llm-aa-res/ls_email_n10_reps3_eval10.pkl', 'rb') as f:
    results = pickle.load(f)

# 加载作者验证结果
with open('llm-verify-res/mistral_7b_blog_1.pkl', 'rb') as f:
    results = pickle.load(f)
```

---

## 📝 提示策略说明

代码支持4种不同的提示策略：

1. **no_guidance**：无指导提示
   - 只提供基本任务说明，不给出任何指导

2. **little_guidance**：少量指导
   - 提示模型不考虑主题差异

3. **grammar**：语法风格
   - 提示模型关注语法风格特征

4. **LIP**：语言信息提示（Linguistically Informed Prompting）
   - 提示模型关注语言特征（短语动词、情态动词、标点、罕见词等）

所有提示词都在 `config.py` 的 `PROMPT_CONFIG` 中定义，可以随时修改。

---

## 🎓 下一步

1. **查看结果**：使用 pickle 加载结果文件进行详细分析
2. **修改实验参数**：编辑 `config.py` 中的 `EXPERIMENT_CONFIG`
3. **尝试不同的 Prompt**：修改 `PROMPT_CONFIG` 中的提示词
4. **运行基线模型**：在 `github_attribution_gpt.py` 中取消注释基线模型代码

---

## 📞 获取帮助

如果遇到问题：

1. 检查 `code/config.py` 中的配置是否正确
2. 运行 `python config.py` 验证配置
3. 查看脚本中的注释和文档字符串
4. 检查数据文件是否存在

---

## 📄 文件结构

```
项目根目录/
├── code/                          # 代码目录
│   ├── config.py                  # 配置文件（重要！）
│   ├── github_attribution_gpt.py  # 作者归属（GPT）
│   ├── github_attribution_mistral.py  # 作者归属（Mistral）
│   ├── github_verify_gpt.py       # 作者验证（GPT）
│   ├── github_verify_mistral.py   # 作者验证（Mistral）
│   └── github_verify_llama2_70b.py  # 作者验证（Llama2）
├── data/                          # 数据目录
│   ├── email_n10_reps3.csv        # 作者归属数据（email, n=10）
│   ├── email_n20_reps3.csv        # 作者归属数据（email, n=20）
│   ├── df_sub_blog_30.csv         # 作者验证数据（blog）
│   └── df_sub_email_30.csv        # 作者验证数据（email）
├── llm-aa-res/                    # 作者归属结果目录（自动创建）
├── llm-verify-res/                # 作者验证结果目录（自动创建）
├── requirements.txt               # Python依赖
└── 运行指南.md                    # 本文件
```

---

**祝使用愉快！** 🎉

