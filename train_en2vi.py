from datasets import load_dataset
from transformers import (
    MT5ForConditionalGeneration,
    MT5Tokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
)

# Base or previously fine-tuned multilingual model
# You can change this to your preferred checkpoint (e.g., "google/mt5-small" or an existing local dir)
model_name = "google/mt5-small"
model = MT5ForConditionalGeneration.from_pretrained(model_name)
tokenizer = MT5Tokenizer.from_pretrained(model_name)

# Load dataset (expects columns 'en' and 'vi')
# Adjust the CSV path if needed
dataset = load_dataset("csv", data_files={"train": "data/it_data.csv"})
dataset = dataset["train"].train_test_split(test_size=0.1)
dataset["validation"] = dataset.pop("test")

# Preprocess
def preprocess(example):
    prefix = "translate English to Vietnamese: "
    inputs = [prefix + ex for ex in example["en"]]
    targets = example["vi"]

    model_inputs = tokenizer(inputs, max_length=128, padding="max_length", truncation=True)
    labels = tokenizer(targets, max_length=128, padding="max_length", truncation=True)

    labels["input_ids"] = [
        [(l if l != tokenizer.pad_token_id else -100) for l in label]
        for label in labels["input_ids"]
    ]
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

tokenized = dataset.map(preprocess, batched=True)

data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

args = TrainingArguments(
    output_dir="./results_en_vi",
    eval_strategy="epoch",
    learning_rate=3e-5,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    num_train_epochs=15,
    save_total_limit=2,
    logging_dir="./logs_en_vi",
    logging_steps=100,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["validation"],
    data_collator=data_collator,
    tokenizer=tokenizer,
)

trainer.train()

model.save_pretrained("./finetuned_mt5_en_vi")
tokenizer.save_pretrained("./finetuned_mt5_en_vi")
