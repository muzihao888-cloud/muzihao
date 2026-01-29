import os
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import BertTokenizer, BertForSequenceClassification, pipeline
import torch
import uvicorn

app = FastAPI()

# 1. 动态加载本地模型 
MODEL_PATH = r"D:\Psychological_Project\model_files"
tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
model = BertForSequenceClassification.from_pretrained(MODEL_PATH)

# 创建情感分析流水线
nlp = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer)

class SentimentRequest(BaseModel):
    text: str
    userId: int = None

@app.post("/predict")
async def predict(request: SentimentRequest):
    try:
        # 2. 深度推理
        results = nlp(request.text)
        raw_label = results[0]['label']
        score = results[0]['score']

        # 3. 灵活性逻辑：根据分值和关键词进行二次细分 (让内容变丰富)
        text = request.text
        advice = ""
        final_label = ""

        # 模拟多维度映射逻辑
        if "压力" in text or "累" in text:
            final_label = "压力过载"
            advice = "检测到您近期压力较大。建议尝试‘番茄工作法’，并给自己安排 15 分钟的冥想时间。"
        elif "失眠" in text or "睡不着" in text:
            final_label = "焦虑倾向"
            advice = "睡眠质量与情绪密切相关。建议睡前远离电子产品，尝试深呼吸法放松神经。"
        elif raw_label == "LABEL_1" or raw_label.upper() == "POSITIVE":
            final_label = "积极向上"
            advice = "太棒了！请继续保持这种阳光的心态，分享这份快乐给身边的人吧。"
        else:
            final_label = "情绪低落"
            advice = "每个人都有低谷期。如果感到难过，不妨写下来或者听一段舒缓的音乐。"

        return {
            "status": "success",
            "result": {
                "label": final_label,
                "score": str(round(score, 4)),
                "advice": advice
            }
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)