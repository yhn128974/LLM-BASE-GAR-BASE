from rouge import Rouge

# 生成文本
generated_text = "it is a nice day today"

# 参考文本列表
reference_text = "today is a nice day"

# 计算ROUGE分数
rouge = Rouge()

# 参数：生成文本，参考文本，直接传入句子的字符串即可
scores = rouge.get_scores(generated_text, reference_text)
print("scores-->", scores)
