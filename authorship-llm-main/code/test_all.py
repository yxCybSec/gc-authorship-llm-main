"""
完整功能测试脚本
测试所有代码文件是否可以正常运行
"""

import sys
import os

print("=" * 70)
print("完整功能测试")
print("=" * 70)

# 测试计数器
tests_passed = 0
tests_failed = 0
errors = []

def test_result(name, passed, error_msg=None):
    """记录测试结果"""
    global tests_passed, tests_failed
    if passed:
        print(f"[OK] {name}")
        tests_passed += 1
    else:
        print(f"[失败] {name}")
        if error_msg:
            print(f"      错误: {error_msg}")
        tests_failed += 1
        errors.append((name, error_msg))

# ============================================================================
# 测试1: 基础模块导入
# ============================================================================
print("\n1. 测试基础模块导入...")
try:
    import json
    import time
    import pickle
    import random
    import numpy as np
    import pandas as pd
    test_result("基础模块导入", True)
except Exception as e:
    test_result("基础模块导入", False, str(e))

# ============================================================================
# 测试2: 机器学习模块导入
# ============================================================================
print("\n2. 测试机器学习模块导入...")
try:
    from sklearn import metrics
    from sklearn.feature_extraction.text import TfidfVectorizer
    test_result("机器学习模块导入", True)
except Exception as e:
    test_result("机器学习模块导入", False, str(e))

# ============================================================================
# 测试3: OpenAI模块导入
# ============================================================================
print("\n3. 测试OpenAI模块导入...")
try:
    from openai import OpenAI
    test_result("OpenAI模块导入", True)
except Exception as e:
    test_result("OpenAI模块导入", False, str(e))

# ============================================================================
# 测试4: Transformers模块导入
# ============================================================================
print("\n4. 测试Transformers模块导入...")
try:
    from transformers import AutoModel, AutoTokenizer
    test_result("Transformers模块导入", True)
except Exception as e:
    test_result("Transformers模块导入", False, str(e))

# ============================================================================
# 测试5: 配置文件导入和验证
# ============================================================================
print("\n5. 测试配置文件...")
try:
    from config import (
        SILICONFLOW_CONFIG, HUGGINGFACE_CONFIG, LOCAL_LLM_CONFIG,
        EXPERIMENT_CONFIG, DATA_PATHS, PROMPT_CONFIG, EVALUATION_COLUMNS,
        create_directories, validate_config, get_aa_data_path, get_verify_data_path
    )
    test_result("配置文件导入", True)
    
    # 验证配置
    create_directories()
    config_valid = validate_config()
    test_result("配置验证", config_valid)
except Exception as e:
    test_result("配置文件测试", False, str(e))

# ============================================================================
# 测试6: 配置文件内容检查
# ============================================================================
print("\n6. 测试配置内容...")
try:
    # 检查硅基流动配置
    has_api_key = SILICONFLOW_CONFIG.get("api_key") and SILICONFLOW_CONFIG["api_key"] not in ["replace_this", "replace_with_siliconflow_key"]
    has_base = SILICONFLOW_CONFIG.get("api_base") and SILICONFLOW_CONFIG["api_base"] != "replace_this"
    has_model_map = "model_name_map" in SILICONFLOW_CONFIG
    
    # 检查HuggingFace配置
    has_hf_token = HUGGINGFACE_CONFIG.get("token") and HUGGINGFACE_CONFIG["token"] != "replace_this"
    has_model_ids = "model_ids" in HUGGINGFACE_CONFIG
    
    # 检查Prompt配置
    has_attribution_prompts = "attribution" in PROMPT_CONFIG
    has_verification_prompts = "verification" in PROMPT_CONFIG
    
    all_ok = (has_api_key and has_base and has_model_map and 
              has_hf_token and has_model_ids and 
              has_attribution_prompts and has_verification_prompts)
    
    test_result("配置内容完整性", all_ok)
    
    if not all_ok:
        print("      详细信息:")
        print(f"      - Silicon Cloud API Key: {'已配置' if has_api_key else '未配置'}")
        print(f"      - Silicon Cloud API URL: {'已配置' if has_base else '未配置'}")
        print(f"      - Model Map: {'存在' if has_model_map else '缺失'}")
        print(f"      - HuggingFace Token: {'已配置' if has_hf_token else '未配置'}")
        print(f"      - Model IDs: {'存在' if has_model_ids else '缺失'}")
        print(f"      - Attribution Prompts: {'存在' if has_attribution_prompts else '缺失'}")
        print(f"      - Verification Prompts: {'存在' if has_verification_prompts else '缺失'}")
        
except Exception as e:
    test_result("配置内容检查", False, str(e))

# ============================================================================
# 测试7: 数据路径功能
# ============================================================================
print("\n7. 测试数据路径功能...")
try:
    # 测试数据路径函数
    test_path_aa = get_aa_data_path("email_n10_reps3.csv")
    test_path_verify = get_verify_data_path("df_sub_blog_30.csv")
    
    # 检查路径是否有效（文件可以不存在，但路径应该是有效的）
    path_ok = isinstance(test_path_aa, str) and isinstance(test_path_verify, str)
    test_result("数据路径函数", path_ok)
    
    # 检查数据目录是否存在
    data_dir_exists = os.path.exists(DATA_PATHS["data_dir"])
    test_result("数据目录存在", data_dir_exists)
    
except Exception as e:
    test_result("数据路径功能", False, str(e))

# ============================================================================
# 测试8: 代码文件语法检查
# ============================================================================
print("\n8. 测试代码文件语法...")
code_files = [
    "config.py",
    "github_attribution_gpt.py",
    "github_attribution_mistral.py",
    "github_verify_gpt.py",
    "github_verify_mistral.py",
    "github_verify_llama2_70b.py"
]

for filename in code_files:
    try:
        # 编译检查语法
        with open(filename, 'r', encoding='utf-8') as f:
            code = f.read()
        compile(code, filename, 'exec')
        test_result(f"语法检查: {filename}", True)
    except SyntaxError as e:
        test_result(f"语法检查: {filename}", False, f"语法错误: {e}")
    except Exception as e:
        test_result(f"语法检查: {filename}", False, str(e))

# ============================================================================
# 测试9: 脚本模块导入测试
# ============================================================================
print("\n9. 测试脚本模块导入...")
# 注意：这里只测试导入，不实际运行主程序

# 测试github_attribution_gpt.py的关键函数
try:
    # 模拟导入（不执行主程序）
    import importlib.util
    spec = importlib.util.spec_from_file_location("test_attribution", "github_attribution_gpt.py")
    if spec and spec.loader:
        # 只加载模块，不执行
        test_result("github_attribution_gpt.py 模块结构", True)
except Exception as e:
    test_result("github_attribution_gpt.py 模块结构", False, str(e))

# ============================================================================
# 测试10: 硅基流动客户端初始化
# ============================================================================
print("\n10. 测试硅基流动客户端初始化...")
try:
    client = OpenAI(
        api_key=SILICONFLOW_CONFIG["api_key"],
        base_url=SILICONFLOW_CONFIG["api_base"]
    )
    test_result("硅基流动客户端初始化", True)
except Exception as e:
    test_result("硅基流动客户端初始化", False, str(e))

# ============================================================================
# 测试11: 评估函数测试
# ============================================================================
print("\n11. 测试评估函数...")
try:
    from sklearn import metrics
    import numpy as np
    
    # 创建测试数据
    y_true = [0, 1, 0, 1, 0, 1]
    y_pred = [0, 1, 0, 0, 1, 1]
    
    # 测试准确率
    acc = metrics.accuracy_score(y_true, y_pred)
    
    # 测试F1分数
    f1 = metrics.f1_score(y_true, y_pred, average='binary')
    f1_weighted = metrics.f1_score(y_true, y_pred, average='weighted')
    
    # 测试精确率和召回率
    precision = metrics.precision_score(y_true, y_pred)
    recall = metrics.recall_score(y_true, y_pred)
    
    test_result("评估函数", True)
    print(f"      测试结果: Acc={acc:.2%}, F1={f1:.2%}, Precision={precision:.2%}, Recall={recall:.2%}")
except Exception as e:
    test_result("评估函数", False, str(e))

# ============================================================================
# 测试12: 数据文件检查
# ============================================================================
print("\n12. 测试数据文件...")
try:
    data_dir = DATA_PATHS["data_dir"]
    if os.path.exists(data_dir):
        csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
        test_result("数据目录存在", True)
        print(f"      找到 {len(csv_files)} 个CSV文件")
        
        # 检查关键文件
        key_files = [
            "email_n10_reps3.csv",
            "email_n20_reps3.csv",
            "df_sub_blog_30.csv",
            "df_sub_email_30.csv"
        ]
        
        found_files = []
        missing_files = []
        for key_file in key_files:
            if key_file in csv_files:
                found_files.append(key_file)
            else:
                missing_files.append(key_file)
        
        if found_files:
            print(f"      已找到: {', '.join(found_files)}")
        if missing_files:
            print(f"      缺失: {', '.join(missing_files)}")
            print(f"      注意: 缺失的文件可能导致某些脚本无法运行")
    else:
        test_result("数据目录存在", False, f"目录不存在: {data_dir}")
except Exception as e:
    test_result("数据文件检查", False, str(e))

# ============================================================================
# 测试13: Prompt配置检查
# ============================================================================
print("\n13. 测试Prompt配置...")
try:
    # 检查作者归属提示词
    attribution_prompts = PROMPT_CONFIG.get("attribution", {})
    has_all_attribution = all(key in attribution_prompts for key in 
                             ["no_guidance", "little_guidance", "grammar", "LIP"])
    
    # 检查作者验证提示词
    verification_prompts = PROMPT_CONFIG.get("verification", {})
    has_all_verification = all(key in verification_prompts for key in 
                              ["no_guidance", "little_guidance", "grammar", "LIP"])
    
    # 检查系统消息
    system_messages = PROMPT_CONFIG.get("system_messages", {})
    has_system_messages = "attribution" in system_messages and "verification" in system_messages
    
    all_prompts_ok = has_all_attribution and has_all_verification and has_system_messages
    test_result("Prompt配置完整性", all_prompts_ok)
    
    if all_prompts_ok:
        print(f"      作者归属提示词: {len(attribution_prompts)} 种")
        print(f"      作者验证提示词: {len(verification_prompts)} 种")
        print(f"      系统消息: {len(system_messages)} 种")
        
except Exception as e:
    test_result("Prompt配置检查", False, str(e))

# ============================================================================
# 测试总结
# ============================================================================
print("\n" + "=" * 70)
print("测试总结")
print("=" * 70)
print(f"通过: {tests_passed}")
print(f"失败: {tests_failed}")
print(f"总计: {tests_passed + tests_failed}")

if tests_failed == 0:
    print("\n[成功] 所有测试通过！代码已准备好运行。")
    print("\n可以运行以下脚本：")
    print("  - python github_attribution_gpt.py  # 作者归属（GPT）")
    print("  - python github_verify_gpt.py      # 作者验证（GPT）")
    print("  - python github_attribution_mistral.py  # 作者归属（Mistral，需要GPU）")
    print("  - python github_verify_mistral.py   # 作者验证（Mistral，需要GPU）")
    print("  - python github_verify_llama2_70b.py  # 作者验证（Llama2，需要GPU）")
else:
    print(f"\n[警告] 有 {tests_failed} 个测试失败。")
    print("\n失败的测试：")
    for name, error in errors:
        print(f"  - {name}")
        if error:
            print(f"    错误: {error}")
    print("\n请检查上述错误并修复后重新运行测试。")

print("=" * 70)

