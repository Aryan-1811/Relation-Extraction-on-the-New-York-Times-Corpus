# %%
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

# ──────────────────────────────────────────────
# Entity marker helper (must match training)
# ──────────────────────────────────────────────
def insert_entity_markers(sent, e1, e2):
    idx1 = sent.find(e1)
    idx2 = sent.find(e2)
    if idx1 == -1 or idx2 == -1 or e1 == '' or e2 == '':
        return f"<e1>{e1}</e1> <e2>{e2}</e2> {sent}"
    if idx1 < idx2:
        sent = sent[:idx2] + f"<e2>{e2}</e2>" + sent[idx2 + len(e2):]
        sent = sent[:idx1] + f"<e1>{e1}</e1>" + sent[idx1 + len(e1):]
    else:
        sent = sent[:idx1] + f"<e1>{e1}</e1>" + sent[idx1 + len(e1):]
        sent = sent[:idx2] + f"<e2>{e2}</e2>" + sent[idx2 + len(e2):]
    return sent

# %%
# Model definition — must match training architecture exactly
class RelationshipExtractionModel(nn.Module):
    def __init__(self, num_labels, tokenizer_len):
        super().__init__()
        self.encoder = AutoModel.from_pretrained('roberta-base')
        self.encoder.resize_token_embeddings(tokenizer_len)
        self.dropout    = nn.Dropout(0.1)
        self.classifier = nn.Linear(768 * 3, num_labels)

    def forward(self, input_ids, attention_mask, e1_pos, e2_pos):
        hidden  = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        B       = hidden.size(0)
        cls_rep = hidden[:, 0, :]
        e1_rep  = hidden[torch.arange(B, device=hidden.device), e1_pos, :]
        e2_rep  = hidden[torch.arange(B, device=hidden.device), e2_pos, :]
        return self.classifier(self.dropout(torch.cat([cls_rep, e1_rep, e2_rep], dim=-1)))

# %%
# Load tokenizer with entity marker special tokens
tokenizer = AutoTokenizer.from_pretrained('./re_tokenizer')
E1_TOKEN_ID = tokenizer.convert_tokens_to_ids("<e1>")
E2_TOKEN_ID = tokenizer.convert_tokens_to_ids("<e2>")

# %%
# Label encoder (sorted — matches training)
label_encoder = {
    'business/company/advisors': 0,
    'business/company/founders': 1,
    'business/company/industry': 2,
    'business/company/major_shareholders': 3,
    'business/company/place_founded': 4,
    'business/company_shareholder/major_shareholder_of': 5,
    'business/person/company': 6,
    'location/administrative_division/country': 7,
    'location/country/administrative_divisions': 8,
    'location/country/capital': 9,
    'location/location/contains': 10,
    'location/neighborhood/neighborhood_of': 11,
    'people/deceased_person/place_of_death': 12,
    'people/ethnicity/geographic_distribution': 13,
    'people/ethnicity/people': 14,
    'people/person/children': 15,
    'people/person/ethnicity': 16,
    'people/person/nationality': 17,
    'people/person/place_lived': 18,
    'people/person/place_of_birth': 19,
    'people/person/profession': 20,
    'people/person/religion': 21,
    'sports/sports_team/location': 22,
    'sports/sports_team_location/teams': 23,
}
reverse_label_encoder = {v: k for k, v in label_encoder.items()}
num_labels = len(label_encoder)

# %%
# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model  = RelationshipExtractionModel(num_labels=num_labels, tokenizer_len=len(tokenizer))
model.load_state_dict(torch.load("relationship_extraction_model.pth", map_location=device))
model.to(device)
model.eval()

# %%
# Inference function
def predict_relationship(sentence, em1_text, em2_text):
    marked  = insert_entity_markers(sentence, em1_text, em2_text)
    encoded = tokenizer.encode_plus(
        marked,
        add_special_tokens=True,
        max_length=256,
        padding='max_length',
        truncation=True,
        return_attention_mask=True,
        return_tensors='pt'
    ).to(device)

    input_ids      = encoded['input_ids']
    attention_mask = encoded['attention_mask']
    ids    = input_ids.squeeze().tolist()
    e1_pos = torch.tensor([ids.index(E1_TOKEN_ID) if E1_TOKEN_ID in ids else 0], device=device)
    e2_pos = torch.tensor([ids.index(E2_TOKEN_ID) if E2_TOKEN_ID in ids else 0], device=device)

    with torch.no_grad():
        outputs = model(input_ids, attention_mask, e1_pos, e2_pos)
        _, pred = torch.max(outputs, dim=1)

    return reverse_label_encoder[pred.item()]

# %%
# Interactive inference
if __name__ == "__main__":
    print("Relation Extraction Inference")
    print("Enter sentence, entity1, entity2 (or 'exit' to quit):")
    while True:
        sentence = input("Sentence >> ")
        if sentence.lower() == "exit":
            break
        em1 = input("Entity 1 >> ")
        em2 = input("Entity 2 >> ")
        prediction = predict_relationship(sentence, em1, em2)
        print(f"Predicted Relationship: {prediction}\n")
