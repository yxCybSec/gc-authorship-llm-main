"""
作者验证任务 - 使用Llama 2 70B模型

功能说明:
- 使用Llama 2 70B模型进行作者验证（Authorship Verification）任务
- 需要大量GPU显存（推荐40GB+）
- 使用transformers进行本地推理（Windows兼容版本）
- 使用GPTQ量化以降低显存需求

使用方法:
1. 配置config.py中的HuggingFace token
2. 确保有足够的GPU显存（40GB+，CPU也可运行但非常慢）
3. 准备数据文件
4. 运行: python github_verify_llama2_70b.py

注意：此版本使用transformers替代vLLM，可在Windows上运行
"""

import os
import time
import json
import pickle
import torch
import pandas as pd
from sklearn import metrics
from huggingface_hub import login
from transformers import AutoTokenizer, AutoModelForCausalLM

# 导入配置文件
from config import (
    HUGGINGFACE_CONFIG, LOCAL_LLM_CONFIG, DATA_PATHS,
    PROMPT_CONFIG, EVALUATION_COLUMNS, create_directories,
    get_aa_data_path, get_verify_data_path
)

# ============================================================================
# 全局配置
# ============================================================================
# 设置GPU设备
cuda_device = LOCAL_LLM_CONFIG["cuda_device"]
device = f"cuda:{cuda_device}" if torch.cuda.is_available() else "cpu"
print(f"使用设备: {device}")
print("警告: Llama 2 70B 模型非常大，需要大量显存。如果显存不足，请考虑使用较小的模型。")

# 登录HuggingFace
login(HUGGINGFACE_CONFIG["token"])

# 模型设置
# 注意: Llama 2 70B需要大量显存，可以使用量化版本
# model_id = "TheBloke/Llama-2-70B-Chat-AWQ"  # AWQ量化版本（需要更长时间但性能相同）
model_id = HUGGINGFACE_CONFIG["model_ids"]["llama2_70b"]

# 检查GPTQ模型在CPU上的兼容性
if not torch.cuda.is_available() and "GPTQ" in model_id:
    print("\n" + "="*60)
    print("错误: GPTQ量化模型需要GPU才能运行！")
    print("="*60)
    print("GPTQ模型无法在CPU上运行。")
    print("\n解决方案:")
    print("1. 使用GPU: 确保有NVIDIA GPU并安装CUDA")
    print("2. 使用其他模型: 考虑使用Mistral-7B (github_verify_mistral.py)")
    print("3. 使用API模型: 使用GPT脚本 (github_verify_gpt.py)")
    print("="*60)
    raise RuntimeError("GPTQ模型需要GPU支持。当前使用CPU，无法加载GPTQ模型。")

print(f"加载模型: {model_id}...")
print("注意: 这可能需要很长时间，模型文件很大...")
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto" if torch.cuda.is_available() else None,
    low_cpu_mem_usage=True
)
if not torch.cuda.is_available():
    model = model.to(device)
model.eval()

# 采样参数
sampling_params = LOCAL_LLM_CONFIG["sampling_params"]


def eval_fn(y_test, y_pred, average='binary', print_flag=True):
    acc = round(metrics.accuracy_score(y_test, y_pred)*100, 2)
    f1 = round(metrics.f1_score(y_test, y_pred, average=average)*100, 2)
    recall = round(metrics.recall_score(y_test, y_pred, average=average)*100, 2)
    precision = round(metrics.precision_score(y_test, y_pred, average=average)*100, 2)
    if print_flag:
        print("Accuracy:", acc, "% | Precision:", precision, "% | Recall:", recall, "% | F1:", f1, "%\n")   
    return acc, precision, recall, f1


def compare_baseline(exp_df_ls, exp_model_ls, exp_method_ls):
    ls_res = []
    for i, df_tmp in enumerate(exp_df_ls):
        ls_res.append((exp_method_ls[i], exp_model_ls[i])+eval_fn(df_tmp["same"], df_tmp["answer"], print_flag=False) + df_tmp.shape)
    res = pd.DataFrame(ls_res, columns=['Prompt', 'Model', 'Accuracy', 'Precision', 'Recall', 'F1', 'Size', 'df.shape[1]'])
    return res


def num_tokens_from_string(texts, model_id):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    encoding = tokenizer(texts)
    num_tokens = len(encoding.input_ids)
    return num_tokens


def run_verfication(df, method, model_name, prompt_prefix, system_msg, ls_df, ls_model, ls_method, prompt_postfix="", print_flag=False):
    ls = []
    start_time = time.time()
    print("\n++++++++++ ", method, model_name, " ++++++++++")
    
    for i in df.index:
        aut_id1, aut_id2 = df.loc[i, 'aut_id1'], df.loc[i, 'aut_id2']
        text1, text2 = df.loc[i, 'text1'].strip(), df.loc[i, 'text2'].strip()
        # prompt = prompt_prefix + f"""The input texts (Text 1 and Text 2) are delimited with triple backticks. ```Text 1: {text1}, \n\nText 2: {text2}```\n\n""" + prompt_postfix
        prompt = f"""<s>[INST] <<SYS>>\n{system_msg}\n<</SYS>>\n\n{prompt_prefix} The input texts (Text 1 and Text 2) are delimited with triple backticks. ```Text 1: {text1}, \n\nText 2: {text2}```\n\n{prompt_postfix}[/INST]"""
        # print('\nprompt + Input texts:', prompt)

        # 使用transformers生成
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=sampling_params.get("max_tokens", 4096),
                temperature=sampling_params.get("temperature", 0.0),
                top_p=sampling_params.get("top_p", 1.0),
                do_sample=sampling_params.get("temperature", 0.0) > 0,
                pad_token_id=tokenizer.eos_token_id
            )
        response_str = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
        
        response = json.loads("{}")
        response['analysis'] = response_str
        if 'True' in response_str or 'true' in response_str:
            response['answer'] = True
        elif 'False' in response_str or 'false' in response_str:
            response['answer'] = False
        else:
            response['answer'] = not(aut_id1 == aut_id2)  # generate a wrong answer
        if print_flag:
            print('Response:\n', response['analysis'], '\nLabel:', aut_id1 == aut_id2)
        
        response["text1"], response["text2"] = text1, text2
        response["author_id1"], response["author_id2"] = aut_id1, aut_id2
        response["tokens"] = inputs.input_ids.shape[1]  # Number of input tokens
        ls.append(response)
        response = None
    df_res = pd.DataFrame(ls)
    ls_df.append(df_res)
    ls_method.append(method)
    ls_model.append(model_name)
    df_res['same'] = df_res.author_id1 == df_res.author_id2
    df_res["answer"] = df_res["answer"].astype('bool')
    eval_fn(df_res["same"], df_res["answer"])
    print("--- Execution Time: %s seconds ---" % round(time.time() - start_time, 2))
    return df_res


if __name__ == "__main__":
    v1, v2, v3, v4 = 'no_guidance', 'little_guidance', 'grammar', 'LIP'
    
    # 从配置文件加载提示词和系统消息
    system_msg = PROMPT_CONFIG["system_messages"]["verification"]
    prompt_config = PROMPT_CONFIG["verification"]
    prompt1 = prompt_config["no_guidance"]
    prompt2 = prompt_config["little_guidance"]
    prompt3 = prompt_config["grammar"]
    prompt4 = prompt_config["LIP"]
    
    # Blog dataset
    print("=" * 50)
    print("Blog Dataset")
    print("=" * 50)
    create_directories()  # 确保目录存在
    df_sub_blog = pd.read_csv(get_verify_data_path("df_sub_blog_30.csv"))
    print(f"df_sub_blog shape: {df_sub_blog.shape}")
    print(f"Model: {model_id}")
    
    for rep in range(1, 4):
        print(f"\n{'='*50}")
        print(f"Repetition {rep}")
        print(f"{'='*50}")
        start_time = time.time()
        ls_llama_blog, ls_model, ls_method = [], [], []
        
        df1 = run_verfication(df_sub_blog, v1, 'llama2-70b', prompt1, system_msg, ls_llama_blog, ls_model, ls_method)
        df2 = run_verfication(df_sub_blog, v2, 'llama2-70b', prompt2, system_msg, ls_llama_blog, ls_model, ls_method)
        df3 = run_verfication(df_sub_blog, v3, 'llama2-70b', prompt3, system_msg, ls_llama_blog, ls_model, ls_method)
        df4 = run_verfication(df_sub_blog, v4, 'llama2-70b', prompt4, system_msg, ls_llama_blog, ls_model, ls_method)
        
        result = compare_baseline(ls_llama_blog, ls_model, ls_method)
        print(f"\nResults for Blog rep {rep}:")
        print(result)
        print(f"Total time: {time.time() - start_time:.2f} seconds")
        
        # Save results
        result_path = os.path.join(DATA_PATHS["verify_res_dir"], f"llama_70b_blog_{rep}.pkl")
        with open(result_path, "wb") as f:
            pickle.dump(ls_llama_blog, f)
    
    # Email dataset
    print("\n" + "=" * 50)
    print("Email Dataset")
    print("=" * 50)
    df_sub_email = pd.read_csv(get_verify_data_path("df_sub_email_30.csv"))
    print(f"df_sub_email shape: {df_sub_email.shape}")
    
    for rep in range(1, 4):
        print(f"\n{'='*50}")
        print(f"Repetition {rep}")
        print(f"{'='*50}")
        start_time = time.time()
        ls_email, ls_model, ls_method = [], [], []
        
        df1 = run_verfication(df_sub_email, v1, 'llama2-70b', prompt1, system_msg, ls_email, ls_model, ls_method)
        df2 = run_verfication(df_sub_email, v2, 'llama2-70b', prompt2, system_msg, ls_email, ls_model, ls_method)
        df3 = run_verfication(df_sub_email, v3, 'llama2-70b', prompt3, system_msg, ls_email, ls_model, ls_method)
        df4 = run_verfication(df_sub_email, v4, 'llama2-70b', prompt4, system_msg, ls_email, ls_model, ls_method)
        
        result = compare_baseline(ls_email, ls_model, ls_method)
        print(f"\nResults for Email rep {rep}:")
        print(result)
        print(f"Total time: {time.time() - start_time:.2f} seconds")
        
        # Save results
        result_path = os.path.join(DATA_PATHS["verify_res_dir"], f"llama_70b_email_{rep}.pkl")
        with open(result_path, "wb") as f:
            pickle.dump(ls_email, f)

