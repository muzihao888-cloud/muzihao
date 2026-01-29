import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments

# 1. 配置基础信息
MODEL_PATH = r"D:\Psychological_Project\model_files"  # 你原本的通用模型路径
OUTPUT_DIR = r"D:\Psychological_Project\my_finetuned_model"  # 训练后的新模型保存路径

# 2. 读取你的“教材”
def load_data(file_path):
    df = pd.read_csv(file_path)
    # 提取文字和标签
    texts = df['text'].tolist()
    labels = df['label'].tolist()
    return texts, labels

# 3. 制作数据集类（把文字变成AI能懂的数字）
class PsychologyDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(texts, truncation=True, padding=True, max_length=128)
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

# 4. 主训练流程
def main():
    print("正在加载通用 BERT 模型...")
    tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
    # num_labels=3 对应我们的 0(正常), 1(焦虑), 2(抑郁)
    model = BertForSequenceClassification.from_pretrained(MODEL_PATH, num_labels=3, ignore_mismatched_sizes=True)

    print("正在读取数据...")
    train_texts, train_labels = load_data("dataset.csv")
    train_dataset = PsychologyDataset(train_texts, train_labels, tokenizer)

    # 训练参数设置（就像上课的课程表）
    training_args = TrainingArguments(
        output_dir='./results',          # 临时输出目录
        num_train_epochs=5,              # 这一批教材学 5 遍
        per_device_train_batch_size=4,   # 一次学 4 句话
        logging_dir='./logs',            # 记录日志
        save_strategy="no",              # 训练中途不保存，省空间
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
    )

    print("开始深度学习训练（Fine-tuning）...")
    trainer.train()

    print(f"训练完成！正在保存新模型到: {OUTPUT_DIR}")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("恭喜！你的专属心理AI诞生了！")

if __name__ == "__main__":
    main()