"""
API和模型配置文件

此文件集中管理所有API密钥、模型配置和路径设置，方便后续扩展和维护。

主要配置项：
1. 硅基流动（Silicon Cloud）配置：用于GPT脚本的API调用
2. HuggingFace配置：用于本地LLM模型的访问
3. 数据路径配置：统一管理数据文件路径
4. 实验配置：实验参数设置
5. Prompt配置：所有提示词模板

使用方法：
1. 配置硅基流动 API Key 和 API URL（如果使用GPT脚本）
2. 配置HuggingFace token（如果使用本地LLM脚本）
3. 根据需要调整模型映射
4. 运行 python config.py 验证配置
"""

import os

# ============================================================================
# 硅基流动 (Silicon Cloud) 配置
# ============================================================================
SILICONFLOW_CONFIG = {
    "api_key": "sk-sdscogahkonptguwifgqidtwvohkzdywmxsevlapagzzbkhp",  # 在硅基流动控制台生成
    "api_base": "https://api.siliconflow.cn/v1",  # API URL
    
    # 模型名称映射：将代码中的逻辑名称映射到硅基流动的实际模型ID
    # 注意：模型名称格式为 "组织名/模型名"，必须与硅基流动控制台中的模型名称完全一致
    # 如需使用其他模型，请运行 python test_models.py 测试可用模型
    "model_name_map": {
        "gpt-4-turbo": "Qwen/Qwen2.5-72B-Instruct",
        "gpt-35-1106": "Qwen/Qwen2.5-72B-Instruct"
    },
    
    # 官方名称映射：用于结果展示时的友好名称
    "official_name_map": {
        "gpt-4-turbo": "Qwen2.5-72B-Instruct",
        "gpt-35-1106": "Qwen2.5-72B-Instruct"
    },
    
    # 嵌入模型（如需启用Ada基线）
    "embedding_model": "BAAI/bge-large-en-v1.5"
}

# ============================================================================
# HuggingFace 配置
# ============================================================================
# 用于访问HuggingFace上的本地LLM模型（Mistral、Llama等）
# 获取方式：https://huggingface.co/settings/tokens
HUGGINGFACE_CONFIG = {
    "token": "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",  # HuggingFace访问令牌
    
    # 模型ID映射：定义使用的模型
    "model_ids": {
        "mistral": "mistralai/Mistral-7B-Instruct-v0.2",      # Mistral-7B模型（需要16GB+显存）
        "llama2_70b": "TheBloke/Llama-2-70B-chat-GPTQ",        # Llama-2-70B模型（需要40GB+显存，使用GPTQ量化）
        "llama2_13b": "TheBloke/Llama-2-13B-chat-GPTQ"         # Llama-2-13B模型（备用选项）
    }
}

# ============================================================================
# 本地LLM配置（使用vLLM）
# ============================================================================
# 用于本地LLM推理的配置（Mistral、Llama等）
# 需要安装vLLM：pip install vllm
LOCAL_LLM_CONFIG = {
    "cuda_device": "0",  # 使用的GPU设备ID（"0"表示第一块GPU，如果有多个GPU可以改为"1", "2"等）
    
    # 采样参数：控制模型生成文本的方式
    "sampling_params": {
        "temperature": 0.0,    # 温度参数（0.0表示确定性输出，值越大越随机）
        "top_p": 1.0,          # 核采样参数（1.0表示考虑所有token）
        "max_tokens": 4096     # 最大生成token数
    }
}

# ============================================================================
# 数据路径配置
# ============================================================================
# 获取项目根目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATHS = {
    "root": PROJECT_ROOT,
    "data_dir": os.path.join(PROJECT_ROOT, "data"),
    "code_dir": os.path.join(PROJECT_ROOT, "code"),
    "aa_res_dir": os.path.join(PROJECT_ROOT, "llm-aa-res"),  # 作者归属结果目录
    "verify_res_dir": os.path.join(PROJECT_ROOT, "llm-verify-res"),  # 作者验证结果目录
    # 原始数据文件（如果存在）
    "blogtext_csv": os.path.join(PROJECT_ROOT, "blogtext.csv"),
    "enron_emails_csv": os.path.join(PROJECT_ROOT, "enron-emails.csv")
}


def get_data_path(filename, data_type="aa"):
    """
    智能获取数据文件路径
    
    优先从llm-aa-res或llm-verify-res目录查找，如果不存在则从data目录查找
    
    Args:
        filename: 文件名（如 "email_n10_reps3.csv"）
        data_type: 数据类型，"aa"表示作者归属，"verify"表示作者验证
    
    Returns:
        数据文件的完整路径
    """
    # 优先路径
    if data_type == "aa":
        primary_path = os.path.join(DATA_PATHS["aa_res_dir"], filename)
    else:  # verify
        primary_path = os.path.join(DATA_PATHS["verify_res_dir"], filename)
    
    # 备用路径（data目录）
    fallback_path = os.path.join(DATA_PATHS["data_dir"], filename)
    
    # 如果优先路径存在，使用优先路径
    if os.path.exists(primary_path):
        return primary_path
    # 否则使用备用路径
    elif os.path.exists(fallback_path):
        print(f"[提示] 从data目录加载数据: {filename}")
        return fallback_path
    else:
        # 如果都不存在，返回优先路径（让pandas报错，便于调试）
        print(f"[警告] 数据文件不存在，尝试路径: {primary_path}")
        return primary_path


# 便捷的数据路径函数
def get_aa_data_path(filename):
    """获取作者归属数据路径"""
    return get_data_path(filename, "aa")


def get_verify_data_path(filename):
    """获取作者验证数据路径"""
    return get_data_path(filename, "verify")

# ============================================================================
# 实验配置
# ============================================================================
EXPERIMENT_CONFIG = {
    "n_eval": 10,  # 每次评估的样本数量
    "data_size": 30,  # 验证任务的数据集大小
    "reps": 3  # 重复实验次数
}

# ============================================================================
# Prompt配置
# ============================================================================
PROMPT_CONFIG = {
    "attribution": {
        "no_guidance": "Given a set of texts with known authors and a query text, determine the author of the query text. ",
        "little_guidance": "Given a set of texts with known authors and a query text, determine the author of the query text. Do not consider topic differences. ",
        "grammar": "Given a set of texts with known authors and a query text, determine the author of the query text. Focus on grammatical styles. ",
        "LIP": "Given a set of texts with known authors and a query text, determine the author of the query text. Analyze the writing styles of the input texts, disregarding the differences in topic and content. Focus on linguistic features such as phrasal verbs, modal verbs, punctuation, rare words, affixes, quantities, humor, sarcasm, typographical errors, and misspellings. "
    },
    "verification": {
        "no_guidance": "Verify if two input texts were written by the same author.",
        "little_guidance": "Verify if two input texts were written by the same author. Analyze the writing styles of the input texts, disregarding the differences in topic and content.",
        "grammar": "Verify if two input texts were written by the same author. Focus on grammatical styles indicative of authorship.",
        "LIP": "Verify if two input texts were written by the same author. Analyze the writing styles of the input texts, disregarding the differences in topic and content. Reasoning based on linguistic features such as phrasal verbs, modal verbs, punctuation, rare words, affixes, quantities, humor, sarcasm, typographical errors, and misspellings. "
    },
    "system_messages": {
        "attribution": """Respond with a JSON object including two key elements:
{
  "analysis": Reasoning behind your answer.
  "answer": The query text's author ID.
}""",
        "verification": """Respond with a JSON object including two key elements:
{
  "analysis": Reasoning behind your answer.
  "answer":  A boolean (True/False) answer.
}
"""
    }
}

# ============================================================================
# 评估指标列名
# ============================================================================
EVALUATION_COLUMNS = {
    "attribution": ['Prompt', 'Model', 'Accuracy', 'Weighted F1', 'Micro F1', 'Macro F1', 'Unsure'],
    "verification": ['Prompt', 'Model', 'Accuracy', 'Precision', 'Recall', 'F1', 'Size', 'df.shape[1]']
}

# ============================================================================
# 辅助函数：创建必要的目录
# ============================================================================
def create_directories():
    """创建必要的目录结构"""
    directories = [
        DATA_PATHS["aa_res_dir"],
        DATA_PATHS["verify_res_dir"]
    ]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    print(f"已创建/确认目录: {directories}")

# ============================================================================
# 辅助函数：验证配置
# ============================================================================
def validate_config():
    """验证配置是否已正确设置"""
    warnings = []
    
    # 检查硅基流动配置
    if not SILICONFLOW_CONFIG["api_key"] or SILICONFLOW_CONFIG["api_key"] in ["replace_this", "replace_with_siliconflow_key"]:
        warnings.append("⚠️  硅基流动 API Key 未配置")
    if not SILICONFLOW_CONFIG["api_base"] or SILICONFLOW_CONFIG["api_base"].startswith("https://example"):
        warnings.append("⚠️  硅基流动 API URL 未配置")
    
    # 检查HuggingFace配置
    if not HUGGINGFACE_CONFIG["token"] or HUGGINGFACE_CONFIG["token"] == "replace_this":
        warnings.append("⚠️  HuggingFace token未配置")
    
    if warnings:
        print("配置检查警告:")
        for warning in warnings:
            print(f"  {warning}")
        print("\n请编辑 config.py 文件配置相应的密钥和端点。")
        return False
    
    print("[OK] 所有配置已正确设置！")
    return True

if __name__ == "__main__":
    # 运行配置检查
    print("=" * 60)
    print("配置检查")
    print("=" * 60)
    create_directories()
    validate_config()
    print("\n配置加载完成！")

