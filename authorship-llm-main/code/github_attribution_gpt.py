"""
作者归属任务 - 使用GPT-3.5和GPT-4模型

功能说明:
- 使用GPT模型进行作者归属（Authorship Attribution）任务
- 评估指标: 准确率(acc)、加权F1(f1_w)、微平均F1(f1_micro)、宏平均F1(f1_macro)
- 每次重复实验中，随机选择n_eval个样本进行评估
- 采样策略: 每次采样新的作者列表，每个作者作为查询作者，标签数量=n
- 重复多次实验以计算平均F1等指标

使用方法:
1. 配置config.py中的硅基流动 API Key 和 API URL
2. 准备数据文件（或使用预处理数据）
3. 运行: python github_attribution_gpt.py
"""

import os
import json
import time
import torch
import pickle
import random
import tiktoken
import py3langid
import numpy as np
import pandas as pd
import torch.nn.functional as F
import email

from sklearn import metrics
from ast import literal_eval
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModel, AutoTokenizer

# 导入配置文件
from config import (
    SILICONFLOW_CONFIG, EXPERIMENT_CONFIG, DATA_PATHS, 
    PROMPT_CONFIG, EVALUATION_COLUMNS, create_directories,
    get_aa_data_path, get_verify_data_path
)

# 模型名称映射：将逻辑名称映射到硅基流动的实际模型
model_name_map = SILICONFLOW_CONFIG["model_name_map"]
official_name_map = SILICONFLOW_CONFIG["official_name_map"]

# ============================================================================
# 全局配置
# ============================================================================
# 每次评估的样本数量（从每个重复实验中选择n_eval个样本进行评估）
N_EVAL = EXPERIMENT_CONFIG["n_eval"]

# 初始化硅基流动客户端
client = OpenAI(
    api_key=SILICONFLOW_CONFIG["api_key"],
    base_url=SILICONFLOW_CONFIG["api_base"]
)

# 评估结果DataFrame的列名
# 用于存储和展示实验结果
ls_col = EVALUATION_COLUMNS["attribution"]

# 基线模型配置字典
# 用于与LLM模型进行对比的基线模型
# dict_baseline: 模型名称到模型标识符的映射
dict_baseline = {
    'TF-IDF': 'TF-IDF',                                    # TF-IDF向量化
    'BERT': 'bert-base-uncased',                          # BERT基础模型
    'RoBERTa': 'roberta-base',                            # RoBERTa基础模型
    'ELECTRA': 'google/electra-base-discriminator',       # ELECTRA模型
    'DeBERTa': 'microsoft/deberta-base'                   # DeBERTa模型
}
# dict_embed_type: 每个模型使用的嵌入类型
# 'bert': 使用BERT系列模型的嵌入
# 'tf-idf': 使用TF-IDF向量化
dict_embed_type = {
    'TF-IDF': 'tf-idf', 
    'BERT': 'bert', 
    'RoBERTa': 'bert', 
    'ELECTRA': 'bert', 
    'DeBERTa': 'bert'
}


# ============================================================================
# 工具函数
# ============================================================================

def num_tokens_from_string(string, encoding_name):
    """
    计算字符串的token数量
    
    Args:
        string: 输入字符串
        encoding_name: 编码模型名称（如"gpt-3.5-turbo"）
    
    Returns:
        token数量
    """
    encoding = tiktoken.encoding_for_model(encoding_name)
    num_tokens = len(encoding.encode(string))
    return num_tokens


def eval_fn(y_test, y_pred):
    """
    计算评估指标
    
    Args:
        y_test: 真实标签
        y_pred: 预测标签
    
    Returns:
        tuple: (准确率, 加权F1, 微平均F1, 宏平均F1)
    """
    acc = round(metrics.accuracy_score(y_test, y_pred) * 100, 2)
    f1_w = round(metrics.f1_score(y_test, y_pred, average='weighted') * 100, 2)
    f1_micro = round(metrics.f1_score(y_test, y_pred, average='micro') * 100, 2)
    f1_macro = round(metrics.f1_score(y_test, y_pred, average='macro') * 100, 2)
    return acc, f1_w, f1_micro, f1_macro


def embed_fn(model_name, texts, baseline_type):
    """
    生成文本嵌入向量
    
    Args:
        model_name: 模型名称
        texts: 文本列表
        baseline_type: 嵌入类型 ('bert', 'tf-idf', 'ada')
    
    Returns:
        嵌入向量张量
    """
    if baseline_type == 'bert':
        # 使用BERT系列模型生成嵌入
        model = AutoModel.from_pretrained(model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        tokenized_texts = tokenizer(
            texts, return_tensors='pt', padding=True, 
            truncation=True, max_length=512
        )
        embedding = model(
            tokenized_texts.input_ids.to(model.device), 
            tokenized_texts.attention_mask.to(model.device)
        ).last_hidden_state.mean(dim=1)
    elif baseline_type == 'tf-idf':
        # 使用TF-IDF生成嵌入
        vectorizer = TfidfVectorizer(
            max_features=3000, analyzer='char', ngram_range=(4, 4)
        )
        embedding = torch.from_numpy(vectorizer.fit_transform(texts).toarray())
    elif baseline_type == 'ada':
        # 使用硅基流动提供的嵌入模型（需要在config.py中配置embedding_model）
        ada_client = OpenAI(
            api_key=SILICONFLOW_CONFIG["api_key"],
            base_url=SILICONFLOW_CONFIG["api_base"]
        )
        ada_response = ada_client.embeddings.create(
            input=texts,
            model=SILICONFLOW_CONFIG["embedding_model"]
        )
        embedding = torch.Tensor([e.embedding for e in ada_response.data])
    return embedding


def run_aa_baseline(df_sub, model_name, baseline_type='bert'):
    """
    运行基线模型进行作者归属
    
    Args:
        df_sub: 包含查询文本和候选文本的DataFrame
        model_name: 模型名称
        baseline_type: 基线类型 ('bert', 'tf-idf')
    
    Returns:
        tuple: (平均指标, 标准差指标)
    """
    ls_acc, ls_f1_w, ls_f1_micro, ls_f1_macro = [], [], [], []

    for i in df_sub.index:
        ls_query_text = df_sub.loc[i, 'query_text']
        ls_potential_text = df_sub.loc[i, 'potential_text']
        
        # 生成嵌入向量
        embed_query_texts = F.normalize(embed_fn(model_name, ls_query_text, baseline_type)) 
        embed_potential_texts = F.normalize(embed_fn(model_name, ls_potential_text, baseline_type))
        
        # 计算相似度并预测
        preds = embed_query_texts @ embed_potential_texts.T
        preds = F.softmax(preds, dim=-1)
        labels = np.arange(0, len(ls_query_text))

        # 评估
        acc, f1_w, f1_micro, f1_macro = eval_fn(labels, preds.argmax(-1).numpy())
        ls_acc.append(acc)
        ls_f1_w.append(f1_w)
        ls_f1_micro.append(f1_micro)
        ls_f1_macro.append(f1_macro)

    # 计算平均值和标准差
    muti_avg = (
        round(np.mean(ls_acc), 2), 
        round(np.mean(ls_f1_w), 2), 
        round(np.mean(ls_f1_micro), 2), 
        round(np.mean(ls_f1_macro), 2)
    )
    muti_std = (
        round(np.std(ls_acc), 2), 
        round(np.std(ls_f1_w), 2), 
        round(np.std(ls_f1_micro), 2), 
        round(np.std(ls_f1_macro), 2)
    )
    return muti_avg, muti_std


def sampler_aa_fn_pro(df, n, reps):
    """
    作者采样函数 - 为作者归属任务生成测试数据
    
    每次采样新的作者列表，每个作者作为查询作者，标签数量=n
    重复多次以计算平均F1等指标
    
    Args:
        df: 包含文本和作者ID的DataFrame
        n: 候选作者数量
        reps: 重复次数
    
    Returns:
        包含查询文本和候选文本的DataFrame
    """
    dict_to_df = []
    ls_unique_author = df.id.unique().tolist()
    
    for _ in range(reps):
        # 随机选择n个作者（使用副本，避免修改原始列表）
        available_authors = ls_unique_author.copy()
        if len(available_authors) < n:
            raise ValueError(f"可用作者数量({len(available_authors)})少于所需数量({n})")
        candidate_authors = random.sample(available_authors, n)
        ls_queries, ls_potential_texts = [], []
        dict_row = {}
        
        # 为每个作者采样查询文本和候选文本
        for author_id in candidate_authors:
            # 获取该作者的所有文本
            author_texts = df.loc[author_id == df.id].text
            if len(author_texts) < 2:
                raise ValueError(f"作者 {author_id} 的文本数量少于2个，无法采样")
            # 从同一作者采样两个文本：一个作为查询，一个作为候选
            sampled_texts = author_texts.sample(2)
            text, text_same_author = sampled_texts.iloc[0], sampled_texts.iloc[1]
            ls_queries.append(text)
            ls_potential_texts.append(text_same_author)

        dict_row["query_text"] = ls_queries
        dict_row["potential_text"] = ls_potential_texts
        dict_to_df.append(dict_row)

    df_sub = pd.DataFrame(dict_to_df)
    return df_sub


def run_aa(df, method, model_name, prompt_input, system_msg, ls_df, ls_model, ls_method, n_eval=N_EVAL):
    """
    运行作者归属实验 - 使用GPT模型
    
    随机选择查询文本子集进行评估
    
    Args:
        df: 包含查询文本和候选文本的DataFrame
        method: 方法名称（如'no_guidance', 'LIP'等）
        model_name: 模型名称（如'gpt-35-turbo', 'gpt-4-turbo'）
        prompt_input: 输入提示词
        system_msg: 系统消息
        ls_df: 结果DataFrame列表
        ls_model: 模型名称列表
        ls_method: 方法名称列表
        n_eval: 评估样本数量
    
    Returns:
        结果DataFrame
    """
    start_time = time.time()
    df_res_all = pd.DataFrame()
    print("\n++++++++++ ", method, model_name, n_eval, " ++++++++++")

    for i in df.index:
        ls_reps = []
        text_label_map = {}
        sampled_queries = []  # 选择用于评估的子集（例如，从10个中选择n_eval个）
        ls_query_text = df.loc[i, 'query_text']
        ls_potential_text = df.loc[i, 'potential_text']
        
        # 随机采样查询文本
        random.seed(0)
        for idx, val in random.sample(list(enumerate(ls_query_text)), n_eval):
            text_label_map[val] = idx
            sampled_queries.append(val)
            
        # 对每个查询文本进行预测
        for query_text in sampled_queries:
            # 将候选文本转换为字典格式（索引: 文本）
            # 这样GPT可以返回索引作为作者ID
            example_texts = json.dumps(dict(enumerate(ls_potential_text)))
            
            # 构建完整的提示词
            # 包含任务说明、查询文本和候选作者文本
            prompt = prompt_input + f"""The input texts are delimited with triple backticks. ```\n\nQuery text: {query_text} \n\nTexts from potential authors: {example_texts}\n\n```"""
                
            # 调用硅基流动 API
            # response_format指定返回JSON格式，便于解析
            # temperature=0确保结果可复现
            # 重要：使用model_name_map将逻辑名称映射到硅基流动模型ID
            raw_response = client.chat.completions.create(
                model=model_name_map[model_name],          # 使用模型映射
                response_format={"type": "json_object"},   # 要求返回JSON格式
                messages=[
                    {"role": "system", "content": system_msg},  # 系统消息：定义输出格式
                    {"role": "user", "content": prompt}        # 用户消息：包含任务和文本
                ], 
                temperature=0  # 温度设为0，确保结果确定性
            )

            response_str = raw_response.choices[0].message.content
            print('\nRaw response content:\n', response_str, '\nLabel:', text_label_map[query_text])
            
            # 解析响应
            try: 
                response = json.loads(response_str, strict=False)
            except json.JSONDecodeError:
                print(f"++++++++++ JSONDecodeError ++++++++++")
                response = json.loads("{}")
                response['analysis'] = response_str
                response['answer'] = -1  # 解析失败时标记为-1

            # 保存结果
            response["query_text"] = query_text
            response["example_texts"] = example_texts
            response["tokens"] = raw_response.usage.total_tokens
            response["label"] = text_label_map[query_text]
            ls_reps.append(response)
            response = None

        # 处理结果
        df_reps = pd.DataFrame(ls_reps)
        df_reps['answer'] = pd.to_numeric(df_reps['answer'], errors='coerce')
        df_reps['answer'] = df_reps['answer'].fillna(-1)  # 无法解析的答案设为-1
        df_res_all = pd.concat([df_res_all, df_reps]).reset_index(drop=True)

    # 保存结果
    ls_df.append(df_res_all)
    ls_method.append(method)
    # 使用official_name_map获取友好的模型名称用于结果展示
    ls_model.append(official_name_map.get(model_name, model_name))
    print("--- Execution Time: %s seconds ---" % round(time.time() - start_time, 2))
    return df_res_all


def eval_all_fn(df_res_all, n_eval):
    """
    评估所有重复实验的结果
    
    对多次重复实验的结果取平均值
    空值或-1答案被视为错误
    
    Args:
        df_res_all: 所有重复实验的结果DataFrame
        n_eval: 每次评估的样本数量（必须与run_aa()中的n_eval相同）
    
    Returns:
        tuple: (平均指标, 标准差指标)
    """
    ls_acc, ls_f1_w, ls_f1_micro, ls_f1_macro = [], [], [], []
    
    # 按n_eval分组评估
    for i in range(0, len(df_res_all.index), n_eval):
        df_reps = df_res_all[i: i+n_eval]
        acc, f1_w, f1_micro, f1_macro = eval_fn(df_reps["label"], df_reps["answer"])
        ls_acc.append(acc)
        ls_f1_w.append(f1_w)
        ls_f1_micro.append(f1_micro)
        ls_f1_macro.append(f1_macro)

    # 计算平均值和标准差
    muti_avg = (
        round(np.mean(ls_acc), 2), 
        round(np.mean(ls_f1_w), 2), 
        round(np.mean(ls_f1_micro), 2), 
        round(np.mean(ls_f1_macro), 2)
    )
    muti_std = (
        round(np.std(ls_acc), 2), 
        round(np.std(ls_f1_w), 2), 
        round(np.std(ls_f1_micro), 2), 
        round(np.std(ls_f1_macro), 2)
    )
    return muti_avg, muti_std


def compare_baseline_mod(df_sub, ls_df, ls_model, ls_method, n_eval=N_EVAL, std_flag=False, baseline_idx=len(dict_baseline)):
    """
    比较基线模型和LLM模型的结果
    
    Args:
        df_sub: 测试数据DataFrame
        ls_df: 结果DataFrame列表
        ls_model: 模型名称列表
        ls_method: 方法名称列表
        n_eval: 评估样本数量
        std_flag: 是否返回标准差
        baseline_idx: 基线模型数量
    
    Returns:
        结果DataFrame（如果std_flag=True则返回两个DataFrame）
    """
    ls_res_avg, ls_res_std = [], []

    # 运行基线模型
    for key, val in list(dict_baseline.items())[:baseline_idx]:
        muti_avg, muti_std = run_aa_baseline(df_sub, val, dict_embed_type[key])
        ls_res_avg.append((key, val) + muti_avg + (0,))
        ls_res_std.append((key, val) + muti_std + (0,))

    # 评估LLM模型
    for i, df_tmp in enumerate(ls_df):
        muti_avg, muti_std = eval_all_fn(df_tmp, n_eval)
        answer_tmp = df_tmp.copy()
        
        # 计算无法确定的答案数量
        unsure_count = abs(answer_tmp[answer_tmp.answer == -1]['answer'].astype('int').sum())
        ls_res_avg.append((ls_method[i], ls_model[i]) + muti_avg + (unsure_count,))
        ls_res_std.append((ls_method[i], ls_model[i]) + muti_std + (None,))
    
    # 创建结果DataFrame
    res_avg = pd.DataFrame(ls_res_avg, columns=ls_col)
    res_std = pd.DataFrame(ls_res_std, columns=ls_col)
    
    if std_flag:
        return res_avg, res_std
    else:
        return res_avg


# ============================================================================
# 数据预处理函数
# ============================================================================

def get_text_from_email(msg):
    """
    从邮件对象中提取文本内容
    
    Args:
        msg: 邮件消息对象
    
    Returns:
        邮件文本内容
    """
    parts = []
    for part in msg.walk():
        if part.get_content_type() == 'text/plain':
            parts.append(part.get_payload())
    return ''.join(parts)


def split_email_addresses(line):
    """
    分离多个邮件地址
    
    Args:
        line: 包含邮件地址的字符串
    
    Returns:
        frozenset: 邮件地址集合
    """
    if line:
        addrs = line.split(',')
        addrs = frozenset(map(lambda x: x.strip(), addrs))
    else:
        addrs = None
    return addrs


def prepare_blog_data():
    """
    准备Blog数据集
    
    步骤:
    1. 加载数据并删除不需要的列
    2. 去除重复文本
    3. 过滤非英语文本
    4. 根据token数量过滤
    5. 过滤作者（至少2篇文本）
    
    Returns:
        处理后的DataFrame
    """
    df = pd.read_csv(DATA_PATHS["blogtext_csv"])
    df.drop(['gender', 'age', 'topic', 'sign', 'date'], axis=1, inplace=True)
    print(f"Initial shape: {df.shape}")
    
    # 去除重复行
    print('Before removing duplicates, df.shape:', df.shape)
    df = df.drop_duplicates(subset=['text'], keep='first').reset_index(drop=True)
    print('New df.shape:', df.shape)
    
    # 语言过滤
    print(f"{df.shape[0]:,}")
    df['lang'] = df['text'].apply(lambda x: py3langid.classify(x)[0])
    print('% of English text:', f"{df[df.lang=='en'].shape[0] / df.shape[0]}")
    df = df[df.lang=='en']
    df.drop('lang', axis=1, inplace=True)
    print(f"{df.shape[0]:,}")
    
    # Token过滤
    df = df[df["text"].apply(lambda x: num_tokens_from_string(x, "gpt-3.5-turbo") < 512)]
    print(f"After token < 512 filter: {df.shape[0]:,}")
    
    df = df[df["text"].apply(lambda x: num_tokens_from_string(x, "gpt-3.5-turbo") > 56)]
    print(f"After token > 56 filter: {df.shape[0]:,}")
    
    # 过滤作者（至少2篇文本）
    v = df.id.value_counts()
    df = df[df.id.isin(v[v >= 2].index)]
    print('# unique authors:', df.id.nunique())
    print('New df.shape:', df.shape)
    
    return df


def prepare_email_data():
    """
    准备Enron邮件数据集
    
    步骤:
    1. 解析邮件对象
    2. 提取文本内容
    3. 处理邮件地址
    4. 去除重复
    5. 创建作者ID
    6. 过滤非英语文本
    7. 根据token数量过滤
    8. 过滤作者（至少2篇文本）
    
    Returns:
        处理后的DataFrame
    """
    emails_df = pd.read_csv(DATA_PATHS["enron_emails_csv"])
    
    # 解析邮件对象
    messages = list(map(email.message_from_string, emails_df['message'])) 
    for key in messages[0].keys():
        emails_df[key] = [doc[key] for doc in messages]
    emails_df['Text'] = list(map(get_text_from_email, messages))
    emails_df['From'] = emails_df['From'].map(split_email_addresses)
    emails_df['To'] = emails_df['To'].map(split_email_addresses)
    del messages
    emails_df = emails_df[['From', 'To', 'Text', 'Date', 'message']]
    
    # 处理多个发件人
    for i in emails_df.index:
        sender = emails_df.loc[i, 'From']
        receiver = emails_df.loc[i, 'To']
        if type(sender) is list and len(sender) > 1:
            print('More than 1 sender:', sender)
    
    emails_df['From'] = emails_df["From"].apply(lambda x: list(x)[0])
    print(f"Email shape: {emails_df.shape}")
    
    # 去除重复
    emails_df = emails_df.drop_duplicates(subset=['Text'], keep='first').reset_index(drop=True)
    print(f"After removing duplicates: {emails_df.shape}")
    
    # 创建作者ID
    mail_corpus = emails_df.copy()
    mail_corpus.columns = ['user', 'receiver', 'text', 'date', 'message_old']
    unique_author = mail_corpus['user'].unique()
    email_mapping = {k: v for k, v in zip(unique_author, range(len(unique_author)))}
    mail_corpus['id'] = mail_corpus['user'].apply(lambda x: 'mail_'+str(email_mapping[x]))
    
    # 清理文本
    print(mail_corpus[mail_corpus['text']==''].shape)
    mail_corpus.text = mail_corpus.text.apply(lambda x: x.strip())
    
    df = mail_corpus[['text', 'id']].copy()
    print(f"Final email shape: {df.shape}")
    
    # 再次去除重复
    print('Before removing duplicates, df.shape:', df.shape)
    df = df.drop_duplicates(subset=['text'], keep='first').reset_index(drop=True)
    print('New df.shape:', df.shape)
    
    # 语言过滤
    print(f"{df.shape[0]:,}")
    df['lang'] = df['text'].apply(lambda x: py3langid.classify(x)[0])
    print('% of English text:', f"{df[df.lang=='en'].shape[0] / df.shape[0]}")
    df = df[df.lang=='en']
    df.drop('lang', axis=1, inplace=True)
    print(f"{df.shape[0]:,}")
    
    # Token过滤
    df = df[df["text"].apply(lambda x: num_tokens_from_string(x, "gpt-3.5-turbo") > 64)]
    print(f"After token > 64 filter: {df.shape[0]:,}")
    
    # 过滤作者（至少2篇文本）
    v = df.id.value_counts()
    df = df[df.id.isin(v[v >= 2].index)]
    print('# unique authors:', df.id.nunique())
    print('New df.shape:', df.shape)
    
    return df


# ============================================================================
# 主程序
# ============================================================================

if __name__ == "__main__":
    # 创建必要的目录
    create_directories()
    
    # ========================================================================
    # 实验配置
    # ========================================================================
    # 模型配置
    # m1: GPT-3.5 模拟模型的标识符（必须与config.py中model_name_map的键一致）
    # m2: GPT-4 模拟模型的标识符（必须与config.py中model_name_map的键一致）
    # 注意：这些名称会通过model_name_map映射到硅基流动中的实际模型ID
    # 如需替换模型，请在config.py中更新model_name_map
    m1, m2 = "gpt-35-1106", "gpt-4-turbo"  # 使用model_name_map中的键
    
    # 提示策略配置
    # v1: no_guidance - 无指导提示
    # v2: little_guidance - 少量指导（不考虑主题差异）
    # v3: grammar - 关注语法风格
    # v4: LIP - 语言信息提示（Linguistically Informed Prompting）
    v1, v2, v3, v4 = 'no_guidance', 'little_guidance', 'grammar', 'LIP'

    # 从配置文件加载提示词
    # 所有提示词统一在config.py中管理，便于修改和复用
    prompt_config = PROMPT_CONFIG["attribution"]
    prompt1 = prompt_config["no_guidance"]      # 无指导提示词
    prompt2 = prompt_config["little_guidance"]  # 少量指导提示词
    prompt3 = prompt_config["grammar"]          # 语法风格提示词
    prompt4 = prompt_config["LIP"]              # LIP提示词
    system_msg = PROMPT_CONFIG["system_messages"]["attribution"]  # 系统消息（定义输出格式）

    # ========================================================================
    # 数据加载
    # ========================================================================
    # 选项1: 从原始数据预处理（取消注释以下行）
    # 如果需要从原始CSV文件开始处理，取消注释：
    # df_blog = prepare_blog_data()   # 处理Blog数据集
    # df_email = prepare_email_data() # 处理Email数据集
    
    # 选项2: 加载预处理数据（推荐）
    # 使用预处理好的数据文件，包含查询文本和候选文本
    print("加载预处理数据...")
    # get_aa_data_path会自动查找数据文件（优先从llm-aa-res，其次从data目录）
    # converters确保列表格式的列被正确解析
    df_10 = pd.read_csv(
        get_aa_data_path("email_n10_reps3.csv"),  # n=10表示10个候选作者
        converters={"query_text": literal_eval, "potential_text": literal_eval}
    )
    print(f"df_10 shape: {df_10.shape}, potential_text length: {len(df_10.loc[0, 'potential_text'])}")
    
    # ========================================================================
    # 运行实验：n=10（10个候选作者）
    # ========================================================================
    print("\n" + "="*60)
    print("运行 n=10 的实验")
    print("="*60)
    start_time = time.time()
    ls_df_10, ls_model_10, ls_method_10 = [], [], []

    # 使用GPT-3.5 Turbo模型运行4种不同的提示策略
    # 每种策略都会产生一组预测结果
    df1_gpt35 = run_aa(df_10, v1, m1, prompt1, system_msg, ls_df_10, ls_model_10, ls_method_10)  # no_guidance
    df2_gpt35 = run_aa(df_10, v2, m1, prompt2, system_msg, ls_df_10, ls_model_10, ls_method_10)  # little_guidance
    df3_gpt35 = run_aa(df_10, v3, m1, prompt3, system_msg, ls_df_10, ls_model_10, ls_method_10)  # grammar
    df4_gpt35 = run_aa(df_10, v4, m1, prompt4, system_msg, ls_df_10, ls_model_10, ls_method_10)  # LIP

    # 使用GPT-4 Turbo模型运行4种不同的提示策略
    # GPT-4通常比GPT-3.5有更好的性能
    df1_gpt4 = run_aa(df_10, v1, m2, prompt1, system_msg, ls_df_10, ls_model_10, ls_method_10)  # no_guidance
    df2_gpt4 = run_aa(df_10, v2, m2, prompt2, system_msg, ls_df_10, ls_model_10, ls_method_10)  # little_guidance
    df3_gpt4 = run_aa(df_10, v3, m2, prompt3, system_msg, ls_df_10, ls_model_10, ls_method_10)  # grammar
    df4_gpt4 = run_aa(df_10, v4, m2, prompt4, system_msg, ls_df_10, ls_model_10, ls_method_10)  # LIP

    # 比较所有方法的结果（包括基线模型和LLM模型）
    # 生成包含准确率、F1分数等指标的汇总表格
    result_10 = compare_baseline_mod(df_10, ls_df_10, ls_model_10, ls_method_10)
    print("\nResults for n=10:")
    print(result_10)
    print(f"Total time: {time.time() - start_time:.2f} seconds")
    
    # ========================================================================
    # 运行实验：n=20（20个候选作者）
    # ========================================================================
    # 加载包含20个候选作者的数据集
    # 更多候选作者意味着更困难的任务
    print("\n" + "="*60)
    print("运行 n=20 的实验")
    print("="*60)
    df_20 = pd.read_csv(
        get_aa_data_path("email_n20_reps3.csv"), 
        converters={"query_text": literal_eval, "potential_text": literal_eval}
    )
    print(f"df_20 shape: {df_20.shape}, potential_text length: {len(df_20.loc[0, 'potential_text'])}")
    
    start_time = time.time()
    ls_df_20, ls_model_20, ls_method_20 = [], [], []

    # GPT-3.5实验
    df1_gpt35 = run_aa(df_20, v1, m1, prompt1, system_msg, ls_df_20, ls_model_20, ls_method_20)
    df2_gpt35 = run_aa(df_20, v2, m1, prompt2, system_msg, ls_df_20, ls_model_20, ls_method_20)
    df3_gpt35 = run_aa(df_20, v3, m1, prompt3, system_msg, ls_df_20, ls_model_20, ls_method_20)
    df4_gpt35 = run_aa(df_20, v4, m1, prompt4, system_msg, ls_df_20, ls_model_20, ls_method_20)

    # GPT-4实验
    df1_gpt4 = run_aa(df_20, v1, m2, prompt1, system_msg, ls_df_20, ls_model_20, ls_method_20)
    df2_gpt4 = run_aa(df_20, v2, m2, prompt2, system_msg, ls_df_20, ls_model_20, ls_method_20)
    df3_gpt4 = run_aa(df_20, v3, m2, prompt3, system_msg, ls_df_20, ls_model_20, ls_method_20)
    df4_gpt4 = run_aa(df_20, v4, m2, prompt4, system_msg, ls_df_20, ls_model_20, ls_method_20)

    # 比较结果（不运行基线模型，baseline_idx=0表示跳过基线模型）
    # 对于n=20的情况，通常只运行LLM模型，因为基线模型计算成本较高
    result_20 = compare_baseline_mod(df_20, ls_df_20, ls_model_20, ls_method_20, baseline_idx=0)
    print("\nResults for n=20:")
    print(result_20)
    print(f"Total time: {time.time() - start_time:.2f} seconds")
    
    # ========================================================================
    # 保存结果
    # ========================================================================
    # 将所有实验结果保存为pickle文件，便于后续分析和可视化
    print("\n保存结果...")
    # 根据实际加载的数据集类型设置保存路径（当前为email数据集）
    # 如果使用blog数据集，文件名应为 ls_blog_n10_reps3_eval10.pkl
    result_path_10 = os.path.join(DATA_PATHS["aa_res_dir"], "ls_email_n10_reps3_eval10.pkl")
    result_path_20 = os.path.join(DATA_PATHS["aa_res_dir"], "ls_email_n20_reps3_eval10.pkl")
    
    # 保存n=10的实验结果
    with open(result_path_10, "wb") as f:
        pickle.dump(ls_df_10, f)
    # 保存n=20的实验结果
    with open(result_path_20, "wb") as f:
        pickle.dump(ls_df_20, f)
    
    print(f"结果已保存到: {result_path_10} 和 {result_path_20}")
    print("\n实验完成！")
    print("="*60)
