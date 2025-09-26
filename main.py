import argparse
import os
import sys
import time
import json
from pathlib import Path
from typing import List, Dict

import torch
import torchvision.transforms as T
from torchvision import models
from PIL import Image
import numpy as np
import pandas as pd
from tqdm import tqdm
import cv2

# Optional: deepface for age & emotion
try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except Exception:
    DEEPFACE_AVAILABLE = False

# -------------------------
# Helpers
# -------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_imagenet_labels():
    # Try to fetch local copy or download mapping at runtime.
    # This URL is a commonly used mapping; if offline, the script will still run but show numeric class.
    url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
    cache_path = Path("imagenet_classes.txt")
    if not cache_path.exists():
        try:
            import urllib.request
            print("Downloading ImageNet labels...")
            urllib.request.urlretrieve(url, cache_path)
        except Exception as e:
            print("Could not download ImageNet labels:", e)
            return None
    with open(cache_path, "r") as f:
        labels = [l.strip() for l in f.readlines()]
    return labels

IMAGENET_LABELS = load_imagenet_labels()

# -------------------------
# Object classifier (ImageNet)
# -------------------------
def build_imagenet_model(name="resnet50"):
    model = models.resnet50(pretrained=True)
    model.eval().to(DEVICE)
    preprocess = T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
    ])
    return model, preprocess

def classify_image(model, preprocess, image_path, topk=5):
    img = Image.open(image_path).convert("RGB")
    x = preprocess(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out = model(x)
        probs = torch.nn.functional.softmax(out, dim=1)[0]
        topk_vals, topk_idx = torch.topk(probs, topk)
        results = []
        for val, idx in zip(topk_vals.cpu().numpy(), topk_idx.cpu().numpy()):
            label = IMAGENET_LABELS[idx] if IMAGENET_LABELS is not None else f"class_{idx}"
            results.append((label, float(val)))
    return results

# -------------------------
# Plant disease detector (training template)
# -------------------------
def train_plant_model(train_loader, val_loader, num_epochs=5):

    from torchvision.models import mobilenet_v2
    model = mobilenet_v2(pretrained=True)
    num_features = model.classifier[1].in_features
    num_classes = 10  # replace with actual
    model.classifier[1] = torch.nn.Linear(num_features, num_classes)
    model = model.to(DEVICE)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    best_acc = 0.0
    for epoch in range(num_epochs):
        model.train()
        for images, labels in tqdm(train_loader, desc=f"Train epoch {epoch}"):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        # validation
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        acc = correct / total if total else 0
        print(f"Epoch {epoch} val acc: {acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), "plant_model_best.pth")
    print("Training complete. Best val acc:", best_acc)
    return model

# -------------------------
# Medical image analyzer (research demo only)
# -------------------------
def load_medical_model():
    """
    Template: use a pretrained backbone and a binary head.
    You must train the head on a medical dataset (e.g., Chest X-ray Pneumonia).
    This function will load weights if available.
    """
    m = models.resnet34(pretrained=True)
    num_features = m.fc.in_features
    m.fc = torch.nn.Linear(num_features, 2)  # e.g., normal vs abnormal
    m = m.to(DEVICE)
    if Path("medical_model.pth").exists():
        m.load_state_dict(torch.load("medical_model.pth", map_location=DEVICE))
        print("Loaded medical_model.pth")
    m.eval()
    return m

def analyze_xray(model, image_path):
    # Basic preprocessing for grayscale X-ray images
    img = Image.open(image_path).convert("RGB")
    preprocess = T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485,0.485,0.485], std=[0.229,0.229,0.229]),
    ])
    x = preprocess(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out = model(x)
        probs = torch.nn.functional.softmax(out, dim=1)[0]
        return {"normal_score": float(probs[0]), "abnormal_score": float(probs[1])}

# -------------------------
# Face analysis (age & emotion) using DeepFace (if available)
# -------------------------
def analyze_face_deepface(image_path):
    if not DEEPFACE_AVAILABLE:
        raise RuntimeError("DeepFace library not available. Install deepface in requirements.")
    resp = DeepFace.analyze(img_path=image_path, actions=['age','emotion'], enforce_detection=False)
    # resp can be dict or list depending on version
    if isinstance(resp, list):
        resp = resp[0]
    age = resp.get('age')
    emotion = resp.get('dominant_emotion') or resp.get('emotion')
    return {"age": age, "emotion": emotion, "emotion_scores": resp.get("emotion")}

# -------------------------
# Realtime webcam pipeline
# -------------------------
def realtime_pipeline(mode="classify"):
    # mode: "classify", "face", "combined"
    model, preprocess = build_imagenet_model()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam")
        return
    print("Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        display = frame.copy()
        if mode in ("classify", "combined"):
            # run object classification on resized center crop every N frames
            img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            inp = preprocess(img_pil).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                out = model(inp)
                probs = torch.nn.functional.softmax(out, dim=1)[0]
                top1 = torch.argmax(probs).item()
                label = IMAGENET_LABELS[top1] if IMAGENET_LABELS else f"class_{top1}"
                score = float(probs[top1])
            cv2.putText(display, f"{label} ({score:.2f})", (10,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        if mode in ("face", "combined") and DEEPFACE_AVAILABLE:
            # detect faces with OpenCV and run DeepFace per face (slow — demo only)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            for (x,y,w,h) in faces:
                roi = frame[y:y+h, x:x+w]
                tmp_path = "_tmp_face.jpg"
                cv2.imwrite(tmp_path, roi)
                try:
                    fa = analyze_face_deepface(tmp_path)
                    txt = f"Age:{int(fa['age'])} Em:{fa['emotion']}"
                except Exception as e:
                    txt = "Face: err"
                cv2.rectangle(display, (x,y),(x+w,y+h),(255,0,0),2)
                cv2.putText(display, txt, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)
        cv2.imshow("MultiVision - realtime", display)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

# -------------------------
# Batch processing
# -------------------------
def batch_process(mode, input_dir: str, output_csv: str):
    model = None
    preprocess = None
    if mode == "classify":
        model, preprocess = build_imagenet_model()
    elif mode == "medical":
        model = load_medical_model()
        preprocess = T.Compose([
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485,0.485,0.485], std=[0.229,0.229,0.229]),
        ])
    results = []
    img_paths = list(Path(input_dir).rglob("*.*"))
    for p in tqdm(img_paths, desc="Processing images"):
        try:
            if mode == "classify":
                res = classify_image(model, preprocess, str(p), topk=1)[0]
                results.append({"image": str(p), "pred": res[0], "score": res[1]})
            elif mode == "medical":
                out = analyze_xray(model, str(p))
                results.append({"image": str(p), **out})
            elif mode == "face":
                if not DEEPFACE_AVAILABLE:
                    raise RuntimeError("deepface missing")
                out = analyze_face_deepface(str(p))
                results.append({"image": str(p), **out})
            else:
                results.append({"image": str(p), "error": "unsupported mode"})
        except Exception as e:
            results.append({"image": str(p), "error": str(e)})
    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False)
    print("Saved results to", output_csv)

# -------------------------
# CLI
# -------------------------
def parse_args():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd")
    # classify
    sp = sub.add_parser("classify")
    sp.add_argument("--image", required=True)
    # plant (train template)
    sp = sub.add_parser("plant")
    sp.add_argument("--train", action="store_true", help="Run training template (you provide dataloaders)")
    # medical
    sp = sub.add_parser("medical")
    sp.add_argument("--image", required=False)
    # face
    sp = sub.add_parser("face")
    sp.add_argument("--image", required=False)
    # realtime
    sp = sub.add_parser("realtime")
    sp.add_argument("--mode", choices=["classify","face","combined"], default="combined")
    # batch
    sp = sub.add_parser("batch")
    sp.add_argument("--mode", choices=["classify","medical","face"], required=True)
    sp.add_argument("--input_dir", required=True)
    sp.add_argument("--output", required=True)
    return p.parse_args()

def main():
    args = parse_args()
    if args.cmd == "classify":
        model, preprocess = build_imagenet_model()
        res = classify_image(model, preprocess, args.image, topk=5)
        print("Top predictions:")
        for lbl, p in res:
            print(f"  {lbl}: {p:.4f}")
    elif args.cmd == "plant":
        print("Plant detector training template. Provide PyTorch dataloaders and call train_plant_model.")
        # For a quick demo, you'd prepare ImageFolder datasets and loaders, then call train_plant_model
        # Example (not run here): train_plant_model(train_loader, val_loader, num_epochs=5)
    elif args.cmd == "medical":
        if not args.image:
            print("To analyze X-ray, pass --image path")
            return
        print("WARNING: medical outputs are research-only. Not a diagnosis.")
        model = load_medical_model()
        out = analyze_xray(model, args.image)
        print("Medical analysis scores:", out)
    elif args.cmd == "face":
        if not args.image:
            print("To analyze face, pass --image path")
            return
        if not DEEPFACE_AVAILABLE:
            print("DeepFace not installed. Install `deepface` or run pip install -r requirements.txt")
            return
        out = analyze_face_deepface(args.image)
        print("Face analysis:", out)
    elif args.cmd == "realtime":
        print("Starting webcam. Ctrl+Q or press q in window to quit.")
        realtime_pipeline(args.mode)
    elif args.cmd == "batch":
        batch_process(args.mode, args.input_dir, args.output)
    else:
        print("No command. Use --help")

if __name__ == "__main__":
    main()
