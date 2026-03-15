#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BERT中文文本分类可解释性分析（Transformers + PyTorch + SHAP）。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, TextClassificationPipeline


# ---------- 通用工具 ----------
def ensure_output_dir(output_dir: str) -> Path:
    """创建输出目录。"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    return out


def get_device_id() -> int:
    """检测运行设备：GPU=0，CPU=-1。"""
    return 0 if torch.cuda.is_available() else -1


# ---------- 模型加载与pipeline ----------
def load_model_and_tokenizer(model_name: str) -> Tuple[AutoModelForSequenceClassification, AutoTokenizer]:
    """
    加载分类模型与tokenizer。
    注意：bert-base-chinese 非下游分类微调模型，分类头随机初始化，仅用于流程演示。
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    return model, tokenizer


def build_text_classification_pipeline(model, tokenizer, max_length: int) -> TextClassificationPipeline:
    """构建TextClassificationPipeline，输出所有类别softmax概率。"""
    return TextClassificationPipeline(
        model=model,
        tokenizer=tokenizer,
        device=get_device_id(),
        truncation=True,
        padding=True,
        max_length=max_length,
        return_all_scores=True,
        function_to_apply="softmax",
    )


def get_label_order(model) -> List[str]:
    """按标签id排序，保证输出列顺序稳定。"""
    cfg = model.config
    if hasattr(cfg, "id2label") and isinstance(cfg.id2label, dict) and len(cfg.id2label) > 0:
        return [cfg.id2label[i] for i in sorted(cfg.id2label.keys())]
    return [f"LABEL_{i}" for i in range(cfg.num_labels)]


# ---------- 预测与SHAP解释 ----------
def predict_proba(texts: List[str], pipe: TextClassificationPipeline, label_order: List[str]) -> np.ndarray:
    """批量预测并返回概率矩阵 shape=(N, C)。"""
    outputs = pipe(texts)
    probs = []
    for sample_scores in outputs:
        score_map = {item["label"]: float(item["score"]) for item in sample_scores}
        probs.append([score_map.get(label, 0.0) for label in label_order])
    return np.array(probs, dtype=np.float32)


def build_shap_explainer(tokenizer: AutoTokenizer, predict_fn):
    """使用Text masker构建token级解释器。"""
    masker = shap.maskers.Text(tokenizer)
    return shap.Explainer(predict_fn, masker=masker, algorithm="partition")


def explain_single_text(explainer, text: str, max_evals: int) -> shap.Explanation:
    """生成单条文本的SHAP解释。"""
    return explainer([text], max_evals=max_evals)


# ---------- 结果导出与可视化 ----------
def save_shap_html(shap_values: shap.Explanation, output_html: Path) -> None:
    """保存shap文本可视化为HTML。"""
    html_obj = shap.plots.text(shap_values[0], display=False)
    html_str = html_obj.data if hasattr(html_obj, "data") else str(html_obj)
    output_html.write_text(html_str, encoding="utf-8")


def select_token_contrib(values: np.ndarray, tokens: np.ndarray) -> np.ndarray:
    """统一处理SHAP维度并选取一个可视化类别的token贡献。"""
    if values.ndim != 2:
        return values.astype(np.float32)
    if values.shape[0] == len(tokens):
        label_idx = int(np.argmax(np.abs(values).sum(axis=0)))
        return values[:, label_idx].astype(np.float32)
    label_idx = int(np.argmax(np.abs(values).sum(axis=1)))
    return values[label_idx, :].astype(np.float32)


def save_token_bar_chart(shap_values: shap.Explanation, output_png: Path, top_k: int = 20) -> None:
    """保存token贡献Top-K柱状图。"""
    values = np.array(shap_values.values[0])
    tokens = np.array(shap_values.data[0])
    token_contrib = select_token_contrib(values, tokens)

    top_idx = np.argsort(np.abs(token_contrib))[::-1][:top_k]
    top_tokens = tokens[top_idx][::-1]
    top_vals = token_contrib[top_idx][::-1]
    colors = ["#d62728" if v > 0 else "#1f77b4" for v in top_vals]

    plt.figure(figsize=(10, 7))
    plt.barh(range(len(top_tokens)), top_vals, color=colors)
    plt.yticks(range(len(top_tokens)), top_tokens)
    plt.title("SHAP Token贡献 Top-K（红=正向，蓝=负向）")
    plt.xlabel("SHAP Value")
    plt.tight_layout()
    plt.savefig(output_png, dpi=200)
    plt.close()


def build_token_importance_table(shap_values: shap.Explanation, output_csv: Path) -> pd.DataFrame:
    """导出token重要性CSV，并返回DataFrame。"""
    values = np.array(shap_values.values[0])
    tokens = list(shap_values.data[0])

    if values.ndim == 2:
        if values.shape[0] == len(tokens):
            contribution = np.mean(values, axis=1)
            importance_abs = np.mean(np.abs(values), axis=1)
        else:
            contribution = np.mean(values, axis=0)
            importance_abs = np.mean(np.abs(values), axis=0)
    else:
        contribution = values
        importance_abs = np.abs(values)

    df = pd.DataFrame({"token": tokens, "contribution": contribution, "importance_abs": importance_abs})
    df = df.sort_values("importance_abs", ascending=False)
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    return df


def export_prediction_json(text: str, probs: np.ndarray, labels: List[str], output_json: Path) -> Dict[str, float]:
    """保存预测JSON，返回score映射。"""
    score_map = {labels[i]: float(probs[0, i]) for i in range(len(labels))}
    pred_label = max(score_map, key=score_map.get)
    payload = {"text": text, "predicted_label": pred_label, "scores": score_map}
    output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return score_map


# ---------- 主入口 ----------
def parse_args():
    """命令行参数。"""
    parser = argparse.ArgumentParser(description="BERT中文文本分类模型可解释性分析（SHAP）")
    parser.add_argument("--text", type=str, default="这家餐厅环境很好，服务也非常周到，下次还会再来。")
    parser.add_argument("--model_name", type=str, default="bert-base-chinese")
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--max_evals", type=int, default=256, help="SHAP评估次数，越大越慢但更稳定")
    parser.add_argument("--output_dir", type=str, default="outputs")
    return parser.parse_args()


def main():
    """串联：加载->预测->解释->可视化->导出。"""
    args = parse_args()
    out_dir = ensure_output_dir(args.output_dir)

    print("=" * 70)
    print("[1/5] 加载模型与tokenizer...")
    model, tokenizer = load_model_and_tokenizer(args.model_name)
    labels = get_label_order(model)
    print(f"模型: {args.model_name}")
    print(f"标签: {labels}")

    print("[2/5] 构建TextClassificationPipeline...")
    pipe = build_text_classification_pipeline(model, tokenizer, args.max_length)

    print("[3/5] 预测文本...")
    probs = predict_proba([args.text], pipe, labels)
    score_map = export_prediction_json(args.text, probs, labels, out_dir / "prediction_result.json")
    for k, v in score_map.items():
        print(f"  - {k}: {v:.4f}")

    print("[4/5] SHAP解释...")
    pred_fn = lambda x: predict_proba(x, pipe, labels)
    explainer = build_shap_explainer(tokenizer, pred_fn)
    shap_values = explain_single_text(explainer, args.text, args.max_evals)

    print("[5/5] 保存可视化与表格...")
    html_path = out_dir / "shap_text_explanation.html"
    png_path = out_dir / "shap_token_bar.png"
    csv_path = out_dir / "token_importance.csv"
    save_shap_html(shap_values, html_path)
    save_token_bar_chart(shap_values, png_path, top_k=20)
    token_df = build_token_importance_table(shap_values, csv_path)

    print("\n输出文件：")
    print(f"- {out_dir / 'prediction_result.json'}")
    print(f"- {html_path}")
    print(f"- {png_path}")
    print(f"- {csv_path}")
    print("\nTop 10 token贡献：")
    print(token_df.head(10).to_string(index=False))
    print("=" * 70)


if __name__ == "__main__":
    main()
