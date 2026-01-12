"""
测试硅基流动可用的模型名称
"""
from openai import OpenAI
from config import SILICONFLOW_CONFIG

print("=" * 60)
print("测试硅基流动模型名称")
print("=" * 60)

# 初始化客户端
client = OpenAI(
    api_key=SILICONFLOW_CONFIG["api_key"],
    base_url=SILICONFLOW_CONFIG["api_base"]
)

# 尝试不同的模型名称格式
# 注意：模型名称需要与硅基流动控制台中显示的完全一致
test_models = [
    "Qwen/Qwen2.5-72B-Instruct",  # 带组织名（最常见格式）
    "deepseek-ai/DeepSeek-V3",  # DeepSeek V3
    "deepseek-ai/DeepSeek-V2.5",  # DeepSeek V2.5
    "deepseek-ai/DeepSeek-V2",  # DeepSeek V2
    "Qwen/Qwen2.5-7B-Instruct",  # 较小的Qwen模型
    "Qwen/Qwen2.5-32B-Instruct",  # 中等Qwen模型
    "Qwen/Qwen2.5-14B-Instruct",  # 中等Qwen模型
    "Qwen2.5-72B-Instruct",  # 不带组织名
    "DeepSeek-V3",  # DeepSeek不带组织名
    "Qwen/Qwen2.5-Coder-32B-Instruct",  # Coder版本
]

print("当前配置的模型名称:")
print(f"  gpt-35-1106 -> {SILICONFLOW_CONFIG['model_name_map']['gpt-35-1106']}")
print(f"  gpt-4-turbo -> {SILICONFLOW_CONFIG['model_name_map']['gpt-4-turbo']}")
print()

print("测试不同的模型名称格式...")
print("-" * 60)

available_models = []  # 存储所有可用的模型

for model_name in test_models:
    try:
        print(f"\n测试模型: {model_name}")
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "user", "content": "Hello"}
            ],
            max_tokens=10
        )
        print(f"  [成功] 模型可用！")
        print(f"  响应: {response.choices[0].message.content[:50]}")
        print(f"\n  *** 找到可用模型: {model_name} ***")
        available_models.append(model_name)
        # 不break，继续测试其他模型
    except Exception as e:
        error_msg = str(e)
        if "does not exist" in error_msg or "20012" in error_msg:
            print(f"  [失败] 模型不存在")
        elif "401" in error_msg:
            print(f"  [失败] 认证失败")
        else:
            print(f"  [失败] 错误: {error_msg[:100]}")

print("\n" + "=" * 60)
if available_models:
    print(f"\n找到 {len(available_models)} 个可用模型：")
    for i, model in enumerate(available_models, 1):
        print(f"  {i}. {model}")
    print("\n建议配置：")
    print(f'  "gpt-35-1106": "{available_models[0]}"')
    if len(available_models) > 1:
        print(f'  "gpt-4-turbo": "{available_models[1] if len(available_models) > 1 else available_models[0]}"')
    else:
        print(f'  "gpt-4-turbo": "{available_models[0]}"')
else:
    print("\n未找到可用模型。请检查：")
    print("1. API 密钥是否正确")
    print("2. 账户是否有权限访问这些模型")
    print("3. 登录硅基流动控制台查看实际可用的模型列表")

