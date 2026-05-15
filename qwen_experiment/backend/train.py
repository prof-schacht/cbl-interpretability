"""Quick training script for CBL — runs standalone, saves weights."""
import os, numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import AdamW
from transformers import get_cosine_schedule_with_warmup, AutoModel, AutoTokenizer, AutoConfig

HF_HOME = "/home/sschacht/qwen_experiment/hf_cache"
os.environ["HF_HOME"] = HF_HOME
os.environ["HF_HUB_CACHE"] = HF_HOME

MODEL_NAME = "Qwen/Qwen3-0.6B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CONCEPT_DIM = 64
NUM_CONCEPTS = 8
BATCH_SIZE = 8
MAX_SEQ_LEN = 128
LR = 5e-4
NUM_EPOCHS = 10

print(f"Loading model on {DEVICE}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=HF_HOME, trust_remote_code=True, padding_side="right")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

config = AutoConfig.from_pretrained(MODEL_NAME, cache_dir=HF_HOME, trust_remote_code=True)
model = AutoModel.from_pretrained(MODEL_NAME, cache_dir=HF_HOME, trust_remote_code=True, torch_dtype=torch.float32, device_map=DEVICE, attn_implementation="eager")
model.eval()
hidden_dim = config.hidden_size
print(f"Hidden dim: {hidden_dim}")

class CBLayer(nn.Module):
    def __init__(self, hidden_dim, concept_dim, num_concepts):
        super().__init__()
        self.probe = nn.Sequential(nn.Linear(hidden_dim, concept_dim), nn.GELU(), nn.Linear(concept_dim, num_concepts))
        self.classifier = nn.Linear(num_concepts, 2)
    def forward(self, hidden_states):
        # Input is already mean-pooled [batch, hidden_dim]
        concepts = self.probe(hidden_states).sigmoid()
        logits = self.classifier(concepts)
        return logits, concepts

cbl = CBLayer(hidden_dim, CONCEPT_DIM, NUM_CONCEPTS).to(DEVICE)

POSITIVE_TEMPLATES = ["This film is great and deeply moving.", "An amazing performance by the entire cast.", "I absolutely loved every minute of this movie.", "Brilliant direction and outstanding acting.", "One of the best films I have ever seen.", "A wonderful and touching story.", "Truly fantastic cinematography and music.", "Highly recommended for everyone.", "This is an excellent piece of filmmaking.", "I really enjoyed this movie very much."]
NEGATIVE_TEMPLATES = ["This film is terrible and boring.", "A horrible performance by the cast.", "I absolutely hated every minute of this movie.", "Terrible direction and awful acting.", "One of the worst films I have ever seen.", "A dreadful and painful story.", "Truly awful cinematography and music.", "Highly not recommended for anyone.", "This is a terrible piece of filmmaking.", "I really disliked this movie very much."]
POSITIVE_WORDS = ["great", "good", "excellent", "amazing", "wonderful", "fantastic", "brilliant", "superb", "outstanding", "love", "beautiful", "enjoy", "perfect", "best", "happy"]
NEGATIVE_WORDS = ["bad", "terrible", "awful", "horrible", "worst", "hate", "poor", "dreadful", "boring", "disappointing", "waste", "ugly", "sad", "stupid", "annoying"]
NEGATION_WORDS = ["not", "no", "never", "neither", "nobody", "nothing", "nowhere", "hardly", "barely", "scarcely"]
INTENSIFIERS = ["very", "really", "extremely", "incredibly", "absolutely", "totally", "completely", "utterly", "perfectly", "quite"]
HEDGING_WORDS = ["maybe", "perhaps", "somewhat", "rather", "fairly", "slightly", "kind of", "sort of", "a bit", "a little"]
CONTRAST_CONJS = ["but", "however", "although", "though", "despite", "nevertheless", "yet", "whereas", "while", "still"]

def generate_concept_labels(text):
    t, w = text.lower(), text.lower().split()
    return [
        float(any(x in t for x in POSITIVE_WORDS)),
        float(any(x in t for x in NEGATIVE_WORDS)),
        float(any(x in w for x in NEGATION_WORDS)),
        float(any(x in w for x in INTENSIFIERS)),
        float("!" in text),
        float(any(x in w for x in CONTRAST_CONJS)),
        float((any(x in t for x in POSITIVE_WORDS) or any(x in t for x in NEGATIVE_WORDS)) and not any(x in t for x in HEDGING_WORDS)),
        float(any(x in t for x in HEDGING_WORDS)),
    ]

def generate_sentence(template):
    words = template.split()
    if len(words) > 3:
        idx = np.random.randint(1, len(words)-1)
        if np.random.random() < 0.3: words.insert(idx, np.random.choice(INTENSIFIERS))
        if np.random.random() < 0.2: words.insert(0, "I think "); words.append(".")
        if np.random.random() < 0.15: words.append("!")
    return " ".join(words)

N = 1000
all_texts, all_labels, all_concepts = [], [], []
for _ in range(N):
    if np.random.random() < 0.5:
        template, label = np.random.choice(POSITIVE_TEMPLATES), 1
    else:
        template, label = np.random.choice(NEGATIVE_TEMPLATES), 0
    text = generate_sentence(template)
    all_texts.append(text)
    all_labels.append(label)
    all_concepts.append(generate_concept_labels(text))

all_concepts, all_labels = np.array(all_concepts), np.array(all_labels)

print("Extracting embeddings...")
all_embeddings = []
for i in range(0, len(all_texts), BATCH_SIZE):
    batch_texts = all_texts[i:i+BATCH_SIZE]
    with torch.no_grad():
        inputs = tokenizer(batch_texts, padding=True, truncation=True, max_length=MAX_SEQ_LEN, return_tensors="pt").to(DEVICE)
        outputs = model(**inputs)
        hidden = outputs.last_hidden_state
        mask = inputs.attention_mask.unsqueeze(-1).expand_as(hidden)
        mean_hidden = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        all_embeddings.append(mean_hidden.cpu().numpy())

all_embeddings = np.concatenate(all_embeddings, axis=0)
X = torch.tensor(all_embeddings)
Y = torch.tensor(all_labels, dtype=torch.float)
C = torch.tensor(all_concepts, dtype=torch.float)

split = int(0.8 * len(X))
idx = np.random.permutation(len(X))
train_dataset = TensorDataset(X[idx[:split]], Y[idx[:split]], C[idx[:split]])
test_dataset = TensorDataset(X[idx[split:]], Y[idx[split:]], C[idx[split:]])
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

print(f"Training on {DEVICE}...")
cbl.train()
optimizer = AdamW(cbl.parameters(), lr=LR, weight_decay=0.01)
scheduler = get_cosine_schedule_with_warmup(optimizer, int(len(train_loader)*NUM_EPOCHS*0.1), len(train_loader)*NUM_EPOCHS)
for epoch in range(NUM_EPOCHS):
    total_loss = 0
    for bx, by, bc in train_loader:
        bx, by, bc = bx.to(DEVICE), by.to(DEVICE), bc.to(DEVICE)
        optimizer.zero_grad()
        logits, pc = cbl(bx)
        loss = nn.CrossEntropyLoss()(logits, by.long()) + 0.5 * nn.BCELoss()(pc, bc)
        loss.backward()
        optimizer.step(); scheduler.step()
        total_loss += loss.item()
    print(f"  Epoch {epoch+1}/{NUM_EPOCHS} | Loss: {total_loss/len(train_loader):.4f}")

cbl.eval()
correct = total = 0
with torch.no_grad():
    for bx, by, bc in test_loader:
        logits, _ = cbl(bx.to(DEVICE))
        correct += (logits.argmax(dim=1).cpu() == by.long()).sum().item()
        total += by.size(0)
print(f"\nTest accuracy: {correct/total*100:.1f}% ({correct}/{total})")

weights_path = "/home/sschacht/qwen_experiment/backend/cbl_weights.pt"
torch.save({"cbl": cbl.state_dict(), "hidden_dim": hidden_dim, "concept_dim": CONCEPT_DIM, "num_concepts": NUM_CONCEPTS}, weights_path)
print(f"Saved weights to {weights_path}")
