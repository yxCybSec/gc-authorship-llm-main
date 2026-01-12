"""
作者验证任务 - 使用GPT模型

功能说明:
- 使用GPT-3.5和GPT-4模型进行作者验证（Authorship Verification）任务
- 判断两段文本是否由同一作者撰写
- 评估指标: 准确率、精确率、召回率、F1分数

使用方法:
1. 配置config.py中的硅基流动 API Key 和 API URL
2. 准备数据文件
3. 运行: python github_verify_gpt.py
"""

import os
import json
import time
import pickle
import random
import tiktoken
import py3langid
import numpy as np
import pandas as pd
import email

from sklearn import metrics
from openai import OpenAI

# 导入配置文件
from config import (
    SILICONFLOW_CONFIG, EXPERIMENT_CONFIG, DATA_PATHS,
    PROMPT_CONFIG, EVALUATION_COLUMNS, create_directories,
    get_aa_data_path, get_verify_data_path
)

# ============================================================================
# 全局配置
# ============================================================================
DATA_SIZE = EXPERIMENT_CONFIG["data_size"]

# 初始化硅基流动客户端
client = OpenAI(
    api_key=SILICONFLOW_CONFIG["api_key"],
    base_url=SILICONFLOW_CONFIG["api_base"]
)

# 模型名称映射
model_name_map = SILICONFLOW_CONFIG["model_name_map"]
official_name_map = SILICONFLOW_CONFIG["official_name_map"]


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
    encoding = tiktoken.encoding_for_model(model_id)
    num_tokens = len(encoding.encode(texts))
    return num_tokens


def get_text_from_email(msg):
    '''To get the content from email objects'''
    parts = []
    for part in msg.walk():
        if part.get_content_type() == 'text/plain':
            parts.append(part.get_payload())
    return ''.join(parts)


def split_email_addresses(line):
    '''To separate multiple email addresses'''
    if line:
        addrs = line.split(',')
        addrs = frozenset(map(lambda x: x.strip(), addrs))
    else:
        addrs = None
    return addrs


def prepare_blog_data():
    """Data Prep (Blog)"""
    df = pd.read_csv(DATA_PATHS["blogtext_csv"])
    df.drop(['gender', 'age', 'topic', 'sign', 'date'], axis=1, inplace=True)
    print(f"Initial shape: {df.shape}")
    
    # Finding and removing duplicate rows
    print('# duplicates:', df.text.duplicated().sum(), 'sanity check:', df.shape[0] - len(set(df.text)))
    print('Before removing duplicates, df.shape:', df.shape)
    df = df.drop_duplicates(subset=['text'], keep='first').reset_index(drop=True)
    print('New df.shape:', df.shape)
    
    # Filter authors with at least 2 texts
    v = df.id.value_counts()
    df = df[df.id.isin(v[v >= 2].index)]
    print('# unique authors', len(df.id.unique()))
    print(f"After filtering authors: {df.shape}")
    
    # Language filtering
    print(f"{df.shape[0]:,}")
    df['lang'] = df['text'].apply(lambda x: py3langid.classify(x)[0])
    print('% of English text:', f"{df[df.lang=='en'].shape[0] / df.shape[0]}")
    df = df[df.lang=='en']
    df.drop('lang', axis=1, inplace=True)
    print(f"{df.shape[0]:,}")
    
    return df


def prepare_email_data():
    """Data Prep (Mail)"""
    emails_df = pd.read_csv(DATA_PATHS["enron_emails_csv"])
    print(f"Initial email shape: {emails_df.shape}")
    
    # Parse the emails into a list email objects
    messages = list(map(email.message_from_string, emails_df['message'])) 
    for key in messages[0].keys():
        emails_df[key] = [doc[key] for doc in messages]
    emails_df['Text'] = list(map(get_text_from_email, messages))
    emails_df['From'] = emails_df['From'].map(split_email_addresses)
    emails_df['To'] = emails_df['To'].map(split_email_addresses)
    del messages
    emails_df = emails_df[['From', 'To', 'Text', 'Date', 'message']]
    
    # Handle multiple senders
    for i in emails_df.index:
        sender = emails_df.loc[i, 'From']
        receiver = emails_df.loc[i, 'To']
        if type(sender) is list and len(sender) > 1:
            print('More than 1 sender:', sender)
    
    emails_df['From'] = emails_df["From"].apply(lambda x: list(x)[0])
    
    # Remove duplicates
    emails_df = emails_df.drop_duplicates(subset=['Text'], keep='first').reset_index(drop=True)
    print(f"After removing duplicates: {emails_df.shape}")
    
    # Create author IDs
    mail_corpus = emails_df.copy()
    mail_corpus.columns = ['user', 'receiver', 'text', 'date', 'message_old']
    unique_author = mail_corpus['user'].unique()
    email_mapping = {k: v for k, v in zip(unique_author, range(len(unique_author)))}
    mail_corpus['id'] = mail_corpus['user'].apply(lambda x: 'mail_'+str(email_mapping[x]))
    
    # Clean data
    df = mail_corpus
    df.drop(['user', 'receiver', 'date', 'message_old'], axis=1, inplace=True)
    print(f"Empty texts: {df[df['text']==''].shape}")
    df.text = df.text.str.strip()
    print(f"After stripping: {df.shape[0]:,}")
    df.dropna(inplace=True)
    print(f"After dropping NA: {df.shape[0]:,}")
    
    # Remove duplicates
    print('# duplicates:', df.text.duplicated().sum(), 'sanity check:', df.shape[0] - len(set(df.text)))
    print('Before removing duplicates, df.shape:', df.shape)
    df = df.drop_duplicates(subset=['text'], keep='first').reset_index(drop=True)
    print('New df.shape:', df.shape)
    
    # Filter authors with at least 2 texts
    v = df.id.value_counts()
    df = df[df.id.isin(v[v >= 2].index)]
    print('# unique authors', len(df.id.unique()))
    print(f"After filtering authors: {df.shape}")
    
    # Language filtering
    print(f"{df.shape[0]:,}")
    df['lang'] = df['text'].apply(lambda x: py3langid.classify(x)[0])
    print('% of English text:', f"{df[df.lang=='en'].shape[0] / df.shape[0]}")
    df = df[df.lang=='en']
    df.drop('lang', axis=1, inplace=True)
    print(f"{df.shape[0]:,}")
    
    return df


def sampler_fn(df, size=DATA_SIZE):
    """Sample a subset in a balanced way"""
    dict_to_df = []
    text_set = set()
    author_ls = random.sample(df.id.unique().tolist(), size*2)

    for i in range(size):
        if i % 2 == 0:  # sample documents from different authors
            if len(author_ls) < 2:
                raise ValueError(f"可用作者数量({len(author_ls)})少于2个")
            aut_id1, aut_id2 = random.sample(author_ls, 2)
            text1 = df[df.id==aut_id1].text.sample(1).values[0]
            text2 = df[df.id==aut_id2].text.sample(1).values[0]
            # 安全地移除作者
            if aut_id1 in author_ls:
                author_ls.remove(aut_id1)
            if aut_id2 in author_ls:
                author_ls.remove(aut_id2)
        else:  # sample documents from same authors to make it balance
            if len(author_ls) < 1:
                raise ValueError("可用作者数量不足")
            same_auth_id = random.choice(author_ls)
            if same_auth_id in author_ls:
                author_ls.remove(same_auth_id)
            aut_id1, aut_id2 = same_auth_id, same_auth_id
            # 检查该作者是否有足够的文本
            author_texts = df[df.id==same_auth_id].text
            if len(author_texts) < 2:
                raise ValueError(f"作者 {same_auth_id} 的文本数量少于2个，无法采样")
            text1, text2 = author_texts.sample(2).tolist()
            while text1 in text_set or text2 in text_set:
                if len(author_texts) < 2:
                    raise ValueError(f"作者 {same_auth_id} 的文本数量不足，无法重新采样")
                text1, text2 = author_texts.sample(2).tolist()
        dict_row = {}
        dict_row["text1"], dict_row["text2"] = text1, text2
        dict_row["aut_id1"], dict_row["aut_id2"] = aut_id1, aut_id2
        text_set.add(text1)
        text_set.add(text2)
        dict_to_df.append(dict_row)

    df_sub = pd.DataFrame(dict_to_df)
    df_sub['same'] = df_sub.aut_id1 == df_sub.aut_id2
    print('# same authors:', df_sub['same'].sum(), '# different authors:', len(np.unique(df_sub.aut_id1)))
    return df_sub


def run_verfication(df, method, model_name, prompt_prefix, system_msg, ls_df, ls_model, ls_method, prompt_postfix=""):
    ls = []
    start_time = time.time()
    print("\n++++++++++ ", method, model_name, " ++++++++++")
    
    for i in df.index:
        aut_id1, aut_id2 = df.loc[i, 'aut_id1'], df.loc[i, 'aut_id2']
        text1, text2 = df.loc[i, 'text1'], df.loc[i, 'text2']
        prompt = prompt_prefix + f"""The input texts (Text 1 and Text 2) are delimited with triple backticks. ```\n\nText 1: {text1}, \n\nText 2: {text2}\n\n```""" + prompt_postfix
        
        raw_response = client.chat.completions.create(
            model=model_name_map[model_name], 
            response_format={"type": "json_object"} if model_name in ["gpt-35-1106", "gpt-4-turbo"] else None, 
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": prompt}
            ], 
            temperature=0
        )
        
        response_str = raw_response.choices[0].message.content
        print('Raw response content:', response_str, '\n')
        try:
            response = json.loads(response_str, strict=False)  
        except json.JSONDecodeError:
            print(f"===== JSONDecodeError =====\n")
            response = json.loads("{}")
            response['answer'] = not(aut_id1 == aut_id2)  # generate a wrong answer when JSONDecodeError occur
            response['analysis'] = 'JSONDecodeError' + response_str
        
        response["text1"], response["text2"] = text1, text2
        response["author_id1"], response["author_id2"] = aut_id1, aut_id2
        response["tokens"] = raw_response.usage.total_tokens
        ls.append(response)
        response = None
    df_res = pd.DataFrame(ls)
    ls_df.append(df_res)
    ls_method.append(method)
    ls_model.append(official_name_map[model_name])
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
    
    # Load or prepare data
    # Uncomment to prepare data from scratch:
    # df_blog = prepare_blog_data()
    # df_sub_blog = sampler_fn(df_blog)
    # df_sub_blog.to_csv("llm-verify-res/df_sub_blog_30.csv", index=False)
    
    # Or load preprocessed data:
    create_directories()  # 确保目录存在
    df_sub = pd.read_csv(get_verify_data_path("df_sub_blog_30.csv"))
    print(f"Loaded data shape: {df_sub.shape}")
    
    # Run experiments
    start_time = time.time()
    ls_df_1, ls_model_1, ls_method_1 = [], [], []

    df1_gpt35 = run_verfication(df_sub, v1, 'gpt-35-1106', prompt1, system_msg, ls_df_1, ls_model_1, ls_method_1)
    df1_gpt4 = run_verfication(df_sub, v1, 'gpt-4-turbo', prompt1, system_msg, ls_df_1, ls_model_1, ls_method_1)

    df2_gpt35 = run_verfication(df_sub, v2, 'gpt-35-1106', prompt2, system_msg, ls_df_1, ls_model_1, ls_method_1)
    df2_gpt4 = run_verfication(df_sub, v2, 'gpt-4-turbo', prompt2, system_msg, ls_df_1, ls_model_1, ls_method_1)

    df3_gpt35 = run_verfication(df_sub, v3, 'gpt-35-1106', prompt3, system_msg, ls_df_1, ls_model_1, ls_method_1)
    df3_gpt4 = run_verfication(df_sub, v3, 'gpt-4-turbo', prompt3, system_msg, ls_df_1, ls_model_1, ls_method_1)

    df4_gpt35 = run_verfication(df_sub, v4, 'gpt-35-1106', prompt4, system_msg, ls_df_1, ls_model_1, ls_method_1)
    df4_gpt4 = run_verfication(df_sub, v4, 'gpt-4-turbo', prompt4, system_msg, ls_df_1, ls_model_1, ls_method_1)

    res1 = compare_baseline(ls_df_1, ls_model_1, ls_method_1)
    print("\nResults:")
    print(res1)
    print(f"Total time: {time.time() - start_time:.2f} seconds")
    
    # Run multiple repetitions
    for rep in range(2, 4):
        print(f"\n{'='*50}")
        print(f"Repetition {rep}")
        print(f"{'='*50}")
        start_time = time.time()
        ls_df, ls_model, ls_method = [], [], []

        df1_gpt35 = run_verfication(df_sub, v1, 'gpt-35-1106', prompt1, system_msg, ls_df, ls_model, ls_method)
        df1_gpt4 = run_verfication(df_sub, v1, 'gpt-4-turbo', prompt1, system_msg, ls_df, ls_model, ls_method)

        df2_gpt35 = run_verfication(df_sub, v2, 'gpt-35-1106', prompt2, system_msg, ls_df, ls_model, ls_method)
        df2_gpt4 = run_verfication(df_sub, v2, 'gpt-4-turbo', prompt2, system_msg, ls_df, ls_model, ls_method)

        df3_gpt35 = run_verfication(df_sub, v3, 'gpt-35-1106', prompt3, system_msg, ls_df, ls_model, ls_method)
        df3_gpt4 = run_verfication(df_sub, v3, 'gpt-4-turbo', prompt3, system_msg, ls_df, ls_model, ls_method)

        df4_gpt35 = run_verfication(df_sub, v4, 'gpt-35-1106', prompt4, system_msg, ls_df, ls_model, ls_method)
        df4_gpt4 = run_verfication(df_sub, v4, 'gpt-4-turbo', prompt4, system_msg, ls_df, ls_model, ls_method)

        res = compare_baseline(ls_df, ls_model, ls_method)
        print(f"\nResults for rep {rep}:")
        print(res)
        print(f"Total time: {time.time() - start_time:.2f} seconds")

