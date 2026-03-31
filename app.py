from sentence_transformers import SentenceTransformer, util
import gradio as gr

model = SentenceTransformer('all-MiniLM-L6-v2')

def encode_sentence(sentence):
    emb = model.encode(sentence, convert_to_tensor=True)
    return emb

def calculate_similarity(sentence1, sentence2):
    emb1 = encode_sentence(sentence1)
    emb2 = encode_sentence(sentence2)
    score = util.cos_sim(emb1, emb2).item()
    return round(score, 3)

iface = gr.Interface(
    fn=calculate_similarity,
    inputs=["text", "text"],
    outputs=["number"],
    title="Semantic Similarity",
    description="Type two sentences and see how semantically they are.",
)

iface.launch()

