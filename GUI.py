import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from skimage.feature import hog
from sklearn.svm import SVC
import joblib
import json

# -------------------------------
# 1. Load nhãn lớp
# -------------------------------
data_dir = r"C:\Nhapmonhocmay\flower_data"
label_file = os.path.join(data_dir, "cat_to_name.json")

if os.path.exists(label_file):
    with open(label_file, "r", encoding="utf-8") as f:
        cat_to_name = json.load(f)
    print(f"Đã tải {len(cat_to_name)} lớp từ cat_to_name.json")
else:
    cat_to_name = {str(i): f"Class {i}" for i in range(0, 102)}
    print("Không tìm thấy cat_to_name.json, dùng tên lớp mặc định")

def get_class_name(pred):
    return cat_to_name.get(str(pred), f"Class {pred}")

# -------------------------------
# 2. Transform
# -------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# -------------------------------
# 3. HOG + Histogram
# -------------------------------
def extract_classical_features_single(image_path):
    img = Image.open(image_path).convert("RGB").resize((224, 224))
    img_array = np.array(img)
    hog_features = hog(img_array, orientations=8,
                       pixels_per_cell=(16, 16),
                       cells_per_block=(1, 1),
                       channel_axis=-1, visualize=False)
    hist_r = np.histogram(img_array[:, :, 0], bins=32, range=(0, 256))[0]
    hist_g = np.histogram(img_array[:, :, 1], bins=32, range=(0, 256))[0]
    hist_b = np.histogram(img_array[:, :, 2], bins=32, range=(0, 256))[0]
    color_hist = np.concatenate([hist_r, hist_g, hist_b])
    return np.concatenate([hog_features, color_hist])

def predict_svm_classical(image_path, svm_model="svm_classical.pkl"):
    try:
        features = extract_classical_features_single(image_path).reshape(1, -1)
        if not os.path.exists(svm_model):
            raise FileNotFoundError(f"Không tìm thấy file SVM: {svm_model}")
        svm = joblib.load(svm_model)
        pred = svm.predict(features)[0]
        return int(pred), get_class_name(pred)
    except Exception as e:
        print("Lỗi SVM Classical:", e)
        return None, None

# -------------------------------
# 4. ResNet50 features + SVM
# -------------------------------
def extract_resnet_features_single(image_path, model, device):
    img = Image.open(image_path).convert("RGB")
    img_tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        feats = model(img_tensor)
    feats = feats.cpu().numpy().reshape(feats.shape[0], -1)
    return feats.squeeze()

def predict_svm_resnet(image_path, svm_model="svm_resnet.pkl",
                       resnet_model="resnet50_feature.pth"):
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        base_model = models.resnet50(pretrained=False)
        feature_extractor = nn.Sequential(*list(base_model.children())[:-1])
        if not os.path.exists(resnet_model):
            raise FileNotFoundError(f"Không tìm thấy file ResNet feature: {resnet_model}")
        try:
            feature_extractor.load_state_dict(torch.load(resnet_model, map_location=device))
        except Exception:
            print("Không thể load state_dict vào feature_extractor; file có thể là state_dict của whole model.")
        feature_extractor = feature_extractor.to(device).eval()
        features = extract_resnet_features_single(image_path, feature_extractor, device).reshape(1, -1)
        if not os.path.exists(svm_model):
            raise FileNotFoundError(f"Không tìm thấy file SVM: {svm_model}")
        svm = joblib.load(svm_model)
        pred = svm.predict(features)[0]
        return int(pred), get_class_name(pred)
    except Exception as e:
        print("Lỗi SVM ResNet:", e)
        return None, None

# -------------------------------
# 5. ResNet50 tinh chỉnh
# -------------------------------
def predict_resnet_finetune(image_path, resnet_model="resnet50_finetune_best.pth"):
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = models.resnet50(pretrained=False)
        num_classes = len(cat_to_name)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        if not os.path.exists(resnet_model):
            raise FileNotFoundError(f"Không tìm thấy file ResNet finetune: {resnet_model}")
        model.load_state_dict(torch.load(resnet_model, map_location=device))
        model = model.to(device).eval()
        img = Image.open(image_path).convert("RGB")
        img_tensor = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = model(img_tensor)
            probs = torch.softmax(outputs, dim=1)
            top5_probs, top5_ids = torch.topk(probs, 5, dim=1)
        top5_probs = top5_probs[0].cpu().numpy()
        top5_ids = top5_ids[0].cpu().numpy().astype(int)
        pred = int(top5_ids[0])
        class_name = get_class_name(pred)
        top5 = [(get_class_name(int(idx)), float(prob)) for idx, prob in zip(top5_ids, top5_probs)]
        return pred, class_name, top5
    except Exception as e:
        print("Lỗi ResNet Finetune:", e)
        return None, None, []

# -------------------------------
# 6. Kết hợp
# -------------------------------
def predict_flower(image_path):
    results = {}
    pred_c, name_c = predict_svm_classical(image_path)
    if pred_c is not None:
        results["SVM_HOG"] = (pred_c, name_c)
    pred_r, name_r = predict_svm_resnet(image_path)
    if pred_r is not None:
        results["SVM_ResNet"] = (pred_r, name_r)
    pred_f, name_f, top5 = predict_resnet_finetune(image_path)
    if pred_f is not None:
        results["ResNet50_Finetune"] = (pred_f, name_f, top5)
    return results

# -------------------------------
# 7. GUI
# -------------------------------
def create_rounded_button(master, text, command, width, height, bg_color, fg_color, hover_color):
    canvas = tk.Canvas(master, width=width, height=height, highlightthickness=0, bg=master.cget("bg"))
    canvas.button_text = text  # Store text for accessibility
    r = 10  # Corner radius
    canvas.create_oval(0, 0, r*2, r*2, fill=bg_color, outline="")
    canvas.create_oval(width-r*2, 0, width, r*2, fill=bg_color, outline="")
    canvas.create_oval(0, height-r*2, r*2, height, fill=bg_color, outline="")
    canvas.create_oval(width-r*2, height-r*2, width, height, fill=bg_color, outline="")
    canvas.create_rectangle(r, 0, width-r, height, fill=bg_color, outline="")
    canvas.create_rectangle(0, r, width, height-r, fill=bg_color, outline="")
    canvas.create_text(width//2, height//2, text=text, font=("Arial", 12, "bold"), fill=fg_color)
    def on_enter(e):
        for item in canvas.find_all():
            canvas.itemconfig(item, fill=hover_color if "oval" in canvas.gettags(item) or "rectangle" in canvas.gettags(item) else fg_color)
    def on_leave(e):
        for item in canvas.find_all():
            canvas.itemconfig(item, fill=bg_color if "oval" in canvas.gettags(item) or "rectangle" in canvas.gettags(item) else fg_color)
    canvas.bind("<Enter>", on_enter)
    canvas.bind("<Leave>", on_leave)
    canvas.bind("<Button-1>", lambda e: command())
    return canvas

def select_image_and_predict():
    image_path = filedialog.askopenfilename(
        filetypes=[("Image files", "*.jpg;*.png;*.jpeg;*.bmp;*.tiff")]
    )
    if not image_path:
        return
    try:
        # Display image
        img = Image.open(image_path)
        img_display = img.resize((300, 300), Image.Resampling.LANCZOS)
        img_tk = ImageTk.PhotoImage(img_display)
        image_label.config(image=img_tk)
        image_label.image = img_tk
        # Predict
        results = predict_flower(image_path)
        output_text.delete(1.0, tk.END)
        output_text.insert(tk.END, f"🌸 FLOWER RECOGNITION 🌸\n", "title")
        output_text.insert(tk.END, f"Image: {os.path.basename(image_path)}\n\n", "subtitle")
        if "SVM_HOG" in results:
            cid, cname = results["SVM_HOG"]
            output_text.insert(tk.END, f"🎯 SVM + HOG: ", "method")
            output_text.insert(tk.END, f"Class {cid} - {cname}\n", "result")
        if "SVM_ResNet" in results:
            cid, cname = results["SVM_ResNet"]
            output_text.insert(tk.END, f"🎯 SVM + ResNet50: ", "method")
            output_text.insert(tk.END, f"Class {cid} - {cname}\n", "result")
        if "ResNet50_Finetune" in results:
            cid, cname, top5 = results["ResNet50_Finetune"]
            output_text.insert(tk.END, f"🎯 ResNet50 Finetune: ", "method")
            output_text.insert(tk.END, f"Class {cid} - {cname}\n", "result")
            output_text.insert(tk.END, "\n📊 TOP 5 PREDICTIONS:\n", "top5_title")
            for i, (cname_top, prob) in enumerate(top5, 1):
                confidence = prob * 100
                output_text.insert(tk.END, f"  {i}. {cname_top}", "top5_item")
                output_text.insert(tk.END, f" ({confidence:.2f}%)\n", "confidence")
        if not results:
            output_text.insert(tk.END, "❌ No results (models may not be loaded or an error occurred).\n", "error")
    except Exception as e:
        messagebox.showerror("❌ ERROR", str(e))

# -------------------------------
# 8. Run GUI
# -------------------------------
if __name__ == "__main__":
    root = tk.Tk()
    root.title("🌸 Flower Recognition 🌸")
    root.geometry("900x700")
    root.configure(bg="#f0f8ff")
    # Set window icon
    try:
        icon = ImageTk.PhotoImage(Image.open("flower_icon.png"))
        root.iconphoto(True, icon)
    except:
        root.iconbitmap(default="")  # Fallback if icon file is missing
    # Style
    style = ttk.Style()
    style.theme_use("clam")
    style.configure("TFrame", background="#f0f8ff")
    # Gradient background simulation
    gradient_frame = tk.Frame(root, bg="#e6f3fa")
    gradient_frame.place(relwidth=1, relheight=1)
    # Title
    title_label = tk.Label(
        gradient_frame,
        text="🌸 FLOWER RECOGNITION 🌸",
        font=("Helvetica", 28, "bold"),
        fg="#d81b60",
        bg="#e6f3fa"
    )
    title_label.pack(pady=20)
    # Button frame
    button_frame = tk.Frame(gradient_frame, bg="#e6f3fa")
    button_frame.pack(pady=10)
    select_button = create_rounded_button(
        button_frame,
        "📁 Select Image",
        select_image_and_predict,
        width=200,
        height=50,
        bg_color="#42a5f5",
        fg_color="white",
        hover_color="#0288d1"
    )
    select_button.pack()
    # Main content frame
    main_frame = tk.Frame(gradient_frame, bg="#e6f3fa")
    main_frame.pack(pady=20, padx=20, fill="both", expand=True)
    # Image frame (card-like)
    image_frame = tk.Frame(main_frame, bg="white", bd=2, relief="flat")
    image_frame.pack(side="left", padx=(0, 20), pady=10, fill="y")
    image_frame.configure(highlightbackground="#bbdefb", highlightthickness=2)
    image_label = tk.Label(
        image_frame,
        text="Image will appear here",
        font=("Helvetica", 12),
        bg="white",
        fg="#90a4ae",
        width=300,
        height=300,
        relief="flat"
    )
    image_label.pack(padx=10, pady=10)
    # Results frame (card-like)
    result_frame = tk.Frame(main_frame, bg="white", bd=2, relief="flat")
    result_frame.pack(side="right", fill="both", expand=True, pady=10)
    result_frame.configure(highlightbackground="#bbdefb", highlightthickness=2)
    # Scrollbar and Text widget
    text_frame = tk.Frame(result_frame, bg="white")
    text_frame.pack(fill="both", expand=True, padx=10, pady=10)
    scrollbar = tk.Scrollbar(text_frame)
    scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
    output_text = tk.Text(
        text_frame,
        height=22,
        width=50,
        wrap=tk.WORD,
        yscrollcommand=scrollbar.set,
        font=("Helvetica", 11),
        bg="white",
        fg="#263238",
        relief="flat"
    )
    output_text.pack(fill="both", expand=True)
    scrollbar.config(command=output_text.yview)
    # Text tags
    output_text.tag_configure("title", font=("Helvetica", 16, "bold"), foreground="#d81b60", justify="center")
    output_text.tag_configure("subtitle", font=("Helvetica", 12), foreground="#78909c", justify="center")
    output_text.tag_configure("method", font=("Helvetica", 12, "bold"), foreground="#0288d1")
    output_text.tag_configure("result", font=("Helvetica", 12), foreground="#2e7d32")
    output_text.tag_configure("top5_title", font=("Helvetica", 13, "bold"), foreground="#7b1fa2")
    output_text.tag_configure("top5_item", font=("Helvetica", 11, "bold"), foreground="#f57c00")
    output_text.tag_configure("confidence", font=("Helvetica", 11), foreground="#78909c")
    output_text.tag_configure("error", font=("Helvetica", 12, "bold"), foreground="#d32f2f")
    # Instruction
    instruction_label = tk.Label(
        gradient_frame,
        text="💡 Click 'Select Image' to identify a flower from an image",
        font=("Helvetica", 10, "italic"),
        fg="#78909c",
        bg="#e6f3fa"
    )
    instruction_label.pack(pady=(10, 0))
    root.mainloop()