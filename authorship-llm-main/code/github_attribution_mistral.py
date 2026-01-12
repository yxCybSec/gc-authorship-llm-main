"""
作者归属任务 - 使用Mistral模型

功能说明:
- 使用Mistral-7B模型进行作者归属（Authorship Attribution）任务
- 需要GPU支持（推荐16GB+显存）
- 使用transformers进行本地推理（Windows兼容版本）

使用方法:
1. 配置config.py中的HuggingFace token
2. 确保有GPU可用（可选，CPU也可运行但较慢）
3. 准备数据文件
4. 运行: python github_attribution_mistral.py

注意：此版本使用transformers替代vLLM，可在Windows上运行
"""

import os
import time
import json
import pickle
import random
import tiktoken
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import re

from ast import literal_eval
from sklearn import metrics
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModel, AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import login

# 导入配置文件
from config import (
    HUGGINGFACE_CONFIG, LOCAL_LLM_CONFIG, EXPERIMENT_CONFIG, 
    DATA_PATHS, PROMPT_CONFIG, EVALUATION_COLUMNS, create_directories,
    get_aa_data_path, get_verify_data_path
)

# ============================================================================
# 全局配置
# ============================================================================
N_EVAL = EXPERIMENT_CONFIG["n_eval"]

# 设置GPU设备
cuda_device = LOCAL_LLM_CONFIG["cuda_device"]
device = f"cuda:{cuda_device}" if torch.cuda.is_available() else "cpu"
print(f"使用设备: {device}")

# 登录HuggingFace
login(HUGGINGFACE_CONFIG["token"])

# 模型设置
model_id = HUGGINGFACE_CONFIG["model_ids"]["mistral"]
print(f"加载模型: {model_id}...")
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto" if torch.cuda.is_available() else None
)
if not torch.cuda.is_available():
    model = model.to(device)
model.eval()

# 采样参数
sampling_params = LOCAL_LLM_CONFIG["sampling_params"]

# 评估结果列名
ls_col = EVALUATION_COLUMNS["attribution"]


def num_tokens_from_string(string, encoding_name):
    encoding = tiktoken.encoding_for_model(encoding_name)
    num_tokens = len(encoding.encode(string))
    return num_tokens


def eval_fn(y_test, y_pred):
    acc = round(metrics.accuracy_score(y_test, y_pred)*100, 2)
    f1_w = round(metrics.f1_score(y_test, y_pred, average='weighted')*100, 2)
    f1_micro = round(metrics.f1_score(y_test, y_pred, average='micro')*100, 2)
    f1_macro = round(metrics.f1_score(y_test, y_pred, average='macro')*100, 2)
    return acc, f1_w, f1_micro, f1_macro


def embed_fn(model_name, texts, baseline_type):
    if baseline_type == 'bert':
        model = AutoModel.from_pretrained(model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        tokenized_texts = tokenizer(texts, return_tensors='pt', padding=True, truncation=True, max_length=512)
        embedding = model(tokenized_texts.input_ids.to(model.device), tokenized_texts.attention_mask.to(model.device)).last_hidden_state.mean(dim=1)
    elif baseline_type == 'tf-idf':
        vectorizer = TfidfVectorizer(max_features=3000, analyzer='char', ngram_range=(4, 4))
        embedding = torch.from_numpy(vectorizer.fit_transform(texts).toarray())
    return embedding


def run_aa_baseline(df_sub, model_name, baseline_type='bert'):
    ls_acc, ls_f1_w, ls_f1_micro, ls_f1_macro = [], [], [], []

    for i in df_sub.index:
        ls_query_text, ls_potential_text = df_sub.loc[i, 'query_text'], df_sub.loc[i, 'potential_text']
        embed_query_texts = F.normalize(embed_fn(model_name, ls_query_text, baseline_type)) 
        embed_potential_texts = F.normalize(embed_fn(model_name, ls_potential_text, baseline_type))
        
        preds = embed_query_texts @ embed_potential_texts.T
        preds = F.softmax(preds, dim=-1)
        labels = np.arange(0, len(ls_query_text))

        acc, f1_w, f1_micro, f1_macro = eval_fn(labels, preds.argmax(-1).numpy())
        ls_acc.append(acc)
        ls_f1_w.append(f1_w)
        ls_f1_micro.append(f1_micro)
        ls_f1_macro.append(f1_macro)

    muti_avg = (round(np.mean(ls_acc), 2), round(np.mean(ls_f1_w), 2), round(np.mean(ls_f1_micro), 2), round(np.mean(ls_f1_macro), 2))
    muti_std = (round(np.std(ls_acc), 2), round(np.std(ls_f1_w), 2), round(np.std(ls_f1_micro), 2), round(np.std(ls_f1_macro), 2))
    return muti_avg, muti_std


def run_aa(df, method, model_name, prompt_input, system_msg, ls_df, ls_model, ls_method, n_eval=N_EVAL):
    """randomly select a subset of query texts"""
    start_time = time.time()
    df_res_all = pd.DataFrame()
    print("\n++++++++++ ", method, model_name, " ++++++++++")

    for i in df.index:
        ls_reps = []
        text_label_map = {}
        sampled_queries = []  # select a subset for evaluation (e.g, n_eval out of 10)
        ls_query_text, ls_potential_text = df.loc[i, 'query_text'], df.loc[i, 'potential_text']
        random.seed(0)
        for idx, val in random.sample(list(enumerate(ls_query_text)), n_eval):
            text_label_map[val] = idx
            sampled_queries.append(val)
            
        for query_text in sampled_queries:
            example_texts = json.dumps(dict(enumerate(ls_potential_text)))
            prompt = f"""<s> [INST] {system_msg} {prompt_input} The input texts are delimited with triple backticks. ```\n\nQuery text: {query_text} \n\nTexts from potential authors: {example_texts}\n\n```[/INST]"""
       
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
            try: 
                response = json.loads(response_str, strict=False)
            except json.JSONDecodeError:
                print(f"\n++++++++++ JSONDecodeError ++++++++++")
                response = json.loads("{}")
                response['analysis'] = response_str
                # ls_possible_ans = [s for s in response_str.split() if s.isdigit()]
                ls_possible_ans = re.findall(r'\d+', response_str)
                if len(ls_possible_ans) > 0:
                    response['answer'] = ls_possible_ans[-1]
                else:
                    response['answer'] = -1
            print('\nRaw response:\n', response['analysis'], '\nModel prediction:', response['answer'], 'Label:', text_label_map[query_text])
                
            response["query_text"], response["example_texts"] = query_text, example_texts
            response["tokens"] = inputs.input_ids.shape[1]
            response["label"] = text_label_map[query_text]
            ls_reps.append(response)

        df_reps = pd.DataFrame(ls_reps)
        df_reps['answer'] = pd.to_numeric(df_reps['answer'], errors='coerce')
        df_reps['answer'] = df_reps['answer'].fillna(-1)
        df_res_all = pd.concat([df_res_all, df_reps]).reset_index(drop=True)

    ls_df.append(df_res_all)
    ls_method.append(method)
    ls_model.append(model_name)
    print("--- Execution Time: %s seconds ---" % round(time.time() - start_time, 2))
    return df_res_all


def eval_all_fn(df_res_all, n_eval):
    """evaluate the entire df of multiple repetitions, take avg of each rep. 
    The null or -1 answers are counted as false
    Make sure n_eval is same in run_aa()"""
    ls_acc, ls_f1_w, ls_f1_micro, ls_f1_macro = [], [], [], []
    for i in range(0, len(df_res_all.index), n_eval):
        df_reps = df_res_all[i: i+n_eval]
        acc, f1_w, f1_micro, f1_macro = eval_fn(df_reps["label"], df_reps["answer"])
        ls_acc.append(acc)
        ls_f1_w.append(f1_w)
        ls_f1_micro.append(f1_micro)
        ls_f1_macro.append(f1_macro)

    muti_avg = (round(np.mean(ls_acc), 2), round(np.mean(ls_f1_w), 2), round(np.mean(ls_f1_micro), 2), round(np.mean(ls_f1_macro), 2))
    muti_std = (round(np.std(ls_acc), 2), round(np.std(ls_f1_w), 2), round(np.std(ls_f1_micro), 2), round(np.std(ls_f1_macro), 2))
    return muti_avg, muti_std


dict_baseline = {'TF-IDF': 'TF-IDF', 'BERT': 'bert-base-uncased', 
                 'RoBERTa': 'roberta-base', 'ELECTRA': 'google/electra-base-discriminator',
                 'DeBERTa': 'microsoft/deberta-base'}
dict_embed_type = {'TF-IDF': 'tf-idf', 'BERT': 'bert', 'RoBERTa': 'bert', 
                   'ELECTRA': 'bert', 'DeBERTa': 'bert'}


def compare_baseline_mod(df_sub, ls_df, ls_model, ls_method, n_eval=N_EVAL, std_flag=False, baseline_idx=len(dict_baseline)):
    ls_res_avg, ls_res_std = [], []

    for key, val in list(dict_baseline.items())[:baseline_idx]:
        muti_avg, muti_std = run_aa_baseline(df_sub, val, dict_embed_type[key])
        ls_res_avg.append((key, val)+muti_avg+(0,))
        ls_res_std.append((key, val)+muti_std+(0,))

    for i, df_tmp in enumerate(ls_df):
        muti_avg, muti_std = eval_all_fn(df_tmp, n_eval)
        answer_tmp = df_tmp.copy()
        
        ls_res_avg.append((ls_method[i], ls_model[i])+muti_avg+(abs(answer_tmp[answer_tmp.answer==-1]['answer'].astype('int').sum()),))
        ls_res_std.append((ls_method[i], ls_model[i])+muti_std+(None,))
    
    res_avg = pd.DataFrame(ls_res_avg, columns=ls_col)
    res_std = pd.DataFrame(ls_res_std, columns=ls_col)
    if std_flag:
        return res_avg, res_std
    else:
        return res_avg


if __name__ == "__main__":
    v1, v2, v3, v4 = 'no_guidance', 'little_guidance', 'grammar', 'LIP'

    # 从配置文件加载提示词
    prompt_config = PROMPT_CONFIG["attribution"]
    prompt1 = prompt_config["no_guidance"]
    prompt2 = prompt_config["little_guidance"]
    prompt3 = prompt_config["grammar"]
    prompt4 = prompt_config["LIP"]
    system_msg = PROMPT_CONFIG["system_messages"]["attribution"]
    
    # Blog dataset
    print("=" * 50)
    print("Blog Dataset")
    print("=" * 50)
    df_10 = pd.read_csv(get_aa_data_path("blog_n10_reps3.csv"), converters={"query_text": literal_eval, "potential_text": literal_eval})
    print(f"df_10 shape: {df_10.shape}, potential_text length: {len(df_10.loc[0, 'potential_text'])}")
    
    start_time = time.time()
    ls_df_10, ls_model_10, ls_method_10 = [], [], []
    df1 = run_aa(df_10, v1, model_id, prompt1, system_msg, ls_df_10, ls_model_10, ls_method_10)
    df2 = run_aa(df_10, v2, model_id, prompt2, system_msg, ls_df_10, ls_model_10, ls_method_10)
    df3 = run_aa(df_10, v3, model_id, prompt3, system_msg, ls_df_10, ls_model_10, ls_method_10)
    df4 = run_aa(df_10, v4, model_id, prompt4, system_msg, ls_df_10, ls_model_10, ls_method_10)
    result_10 = compare_baseline_mod(df_10, ls_df_10, ls_model_10, ls_method_10, baseline_idx=0)
    print("\nResults for Blog n=10:")
    print(result_10)
    print(f"Total time: {time.time() - start_time:.2f} seconds")
    
    df_20 = pd.read_csv(get_aa_data_path("blog_n20_reps3.csv"), converters={"query_text": literal_eval, "potential_text": literal_eval})
    print(f"\ndf_20 shape: {df_20.shape}, potential_text length: {len(df_20.loc[0, 'potential_text'])}")
    
    start_time = time.time()
    ls_df_20, ls_model_20, ls_method_20 = [], [], []
    df1 = run_aa(df_20, v1, model_id, prompt1, system_msg, ls_df_20, ls_model_20, ls_method_20)
    df2 = run_aa(df_20, v2, model_id, prompt2, system_msg, ls_df_20, ls_model_20, ls_method_20)
    df3 = run_aa(df_20, v3, model_id, prompt3, system_msg, ls_df_20, ls_model_20, ls_method_20)
    df4 = run_aa(df_20, v4, model_id, prompt4, system_msg, ls_df_20, ls_model_20, ls_method_20)
    result_20 = compare_baseline_mod(df_20, ls_df_20, ls_model_20, ls_method_20, baseline_idx=0)
    print("\nResults for Blog n=20:")
    print(result_20)
    print(f"Total time: {time.time() - start_time:.2f} seconds")
    
    # Email dataset
    print("\n" + "=" * 50)
    print("Email Dataset")
    print("=" * 50)
    df_10 = pd.read_csv(get_aa_data_path("email_n10_reps3.csv"), converters={"query_text": literal_eval, "potential_text": literal_eval})
    print(f"df_10 shape: {df_10.shape}, potential_text length: {len(df_10.loc[0, 'potential_text'])}")
    
    # 使用配置文件中的system_msg（与blog数据集相同）
    
    start_time = time.time()
    ls_df_10, ls_model_10, ls_method_10 = [], [], []
    df1 = run_aa(df_10, v1, model_id, prompt1, system_msg, ls_df_10, ls_model_10, ls_method_10)
    df2 = run_aa(df_10, v2, model_id, prompt2, system_msg, ls_df_10, ls_model_10, ls_method_10)
    df3 = run_aa(df_10, v3, model_id, prompt3, system_msg, ls_df_10, ls_model_10, ls_method_10)
    df4 = run_aa(df_10, v4, model_id, prompt4, system_msg, ls_df_10, ls_model_10, ls_method_10)
    result_10 = compare_baseline_mod(df_10, ls_df_10, ls_model_10, ls_method_10, baseline_idx=0)
    print("\nResults for Email n=10:")
    print(result_10)
    print(f"Total time: {time.time() - start_time:.2f} seconds")
    
    df_20 = pd.read_csv(get_aa_data_path("email_n20_reps3.csv"), converters={"query_text": literal_eval, "potential_text": literal_eval})
    print(f"\ndf_20 shape: {df_20.shape}, potential_text length: {len(df_20.loc[0, 'potential_text'])}")
    
    start_time = time.time()
    ls_df_20, ls_model_20, ls_method_20 = [], [], []
    df1 = run_aa(df_20, v1, model_id, prompt1, system_msg, ls_df_20, ls_model_20, ls_method_20)
    df2 = run_aa(df_20, v2, model_id, prompt2, system_msg, ls_df_20, ls_model_20, ls_method_20)
    df3 = run_aa(df_20, v3, model_id, prompt3, system_msg, ls_df_20, ls_model_20, ls_method_20)
    df4 = run_aa(df_20, v4, model_id, prompt4, system_msg, ls_df_20, ls_model_20, ls_method_20)
    result_20 = compare_baseline_mod(df_20, ls_df_20, ls_model_20, ls_method_20, baseline_idx=0)
    print("\nResults for Email n=20:")
    print(result_20)
    print(f"Total time: {time.time() - start_time:.2f} seconds")

