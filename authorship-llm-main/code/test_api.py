"""
测试硅基流动 API 连接
"""
from openai import OpenAI
from config import SILICONFLOW_CONFIG

print("=" * 60)
print("测试硅基流动 API 连接")
print("=" * 60)

# 显示配置信息（隐藏部分密钥）
api_key = SILICONFLOW_CONFIG["api_key"]
print(f"API Key: {api_key[:10]}...{api_key[-10:]}")
print(f"API Base: {SILICONFLOW_CONFIG['api_base']}")
print(f"模型映射: {SILICONFLOW_CONFIG['model_name_map']}")
print()

# 初始化客户端
try:
    client = OpenAI(
        api_key=SILICONFLOW_CONFIG["api_key"],
        base_url=SILICONFLOW_CONFIG["api_base"]
    )
    print("[OK] 客户端初始化成功")
except Exception as e:
    print(f"[失败] 客户端初始化失败: {e}")
    exit(1)

# 测试简单调用
print("\n测试 API 调用...")
try:
    # 使用一个简单的模型名称测试
    test_model = SILICONFLOW_CONFIG["model_name_map"]["gpt-35-1106"]
    print(f"使用模型: {test_model}")
    
    response = client.chat.completions.create(
        model=test_model,
        messages=[
            {"role": "user", "content": "Hello, 请回复'测试成功'"}
        ],
        max_tokens=50
    )
    
    print(f"[成功] API 调用成功！")
    print(f"响应内容: {response.choices[0].message.content}")
    print(f"使用 tokens: {response.usage.total_tokens}")
    
except Exception as e:
    print(f"[失败] API 调用失败: {e}")
    print(f"错误类型: {type(e).__name__}")
    
    # 提供一些调试信息
    if "401" in str(e) or "invalid" in str(e).lower():
        print("\n⚠️  API 密钥认证失败！")
        print("\n可能的原因和解决方案：")
        print("1. API 密钥无效或已过期")
        print("   → 请登录硅基流动控制台，重新生成 API Key")
        print("2. API 密钥格式不正确（可能包含空格或特殊字符）")
        print("   → 请确保完整复制密钥，前后没有空格")
        print("3. API 密钥未激活")
        print("   → 请检查硅基流动控制台中 API Key 的状态")
        print("4. 账户余额不足或账户被限制")
        print("   → 请检查账户状态和余额")
        print("\n建议操作：")
        print("1. 登录 https://siliconflow.cn/ 控制台")
        print("2. 进入 API Key 管理页面")
        print("3. 检查当前密钥状态，或创建新的 API Key")
        print("4. 将新密钥完整复制到 config.py 中的 api_key 字段")
    elif "404" in str(e) or "not found" in str(e).lower():
        print("\n可能的原因：")
        print("1. 模型名称不存在")
        print("2. 请检查 config.py 中的 model_name_map 配置")
        print("3. 请确认该模型在硅基流动中可用")
    elif "429" in str(e):
        print("\n可能的原因：")
        print("1. API 调用频率限制")
        print("2. 账户余额不足")

print("\n" + "=" * 60)

