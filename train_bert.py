"""Fine-tune DistilBERT on the cleaned data. Needs a GPU (e.g. Google Colab).

Usage: pip install -r requirements-train.txt && python train_bert.py
"""
from datasets import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments)

from train import SEED, load_articles

NAME = "distilbert-base-uncased"


def main():
    data = load_articles().sample(10000, random_state=SEED)
    tokenizer = AutoTokenizer.from_pretrained(NAME)
    # Original sentences go in: no stop-word removal, so "not" is preserved.
    dataset = Dataset.from_pandas(data, preserve_index=False).map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=256), batched=True
    ).train_test_split(test_size=0.2, seed=SEED)
    model = AutoModelForSequenceClassification.from_pretrained(NAME, num_labels=2)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(output_dir="bert_results", num_train_epochs=2,
                               per_device_train_batch_size=16, report_to="none"),
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        processing_class=tokenizer,
    )
    trainer.train()
    output = trainer.predict(dataset["test"])
    accuracy = (output.predictions.argmax(axis=1) == output.label_ids).mean()
    print(f"Test accuracy: {accuracy:.4f}")
    trainer.save_model("models/bert_v2")


if __name__ == "__main__":
    main()
