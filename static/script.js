const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const fileNameEl = document.getElementById("fileName");
const predictBtn = document.getElementById("predictBtn");
const resultEl = document.getElementById("result");
const errorBox = document.getElementById("errorBox");
const loadingEl = document.getElementById("loading");
const originalImg = document.getElementById("originalImg");
const gradcamImg = document.getElementById("gradcamImg");
const predictionHeadline = document.getElementById("predictionHeadline");
const probBars = document.getElementById("probBars");

let selectedFile = null;

dropzone.addEventListener("click", () => fileInput.click());

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});

dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length) {
    handleFile(e.dataTransfer.files[0]);
  }
});

fileInput.addEventListener("change", () => {
  if (fileInput.files.length) handleFile(fileInput.files[0]);
});

function handleFile(file) {
  if (!["image/jpeg", "image/png"].includes(file.type)) {
    showError("Please choose a JPEG or PNG image.");
    return;
  }
  selectedFile = file;
  fileNameEl.textContent = `Selected: ${file.name}`;
  predictBtn.disabled = false;
  hideError();
  resultEl.classList.add("hidden");
}

predictBtn.addEventListener("click", async () => {
  if (!selectedFile) return;

  hideError();
  resultEl.classList.add("hidden");
  loadingEl.classList.remove("hidden");
  predictBtn.disabled = true;

  const formData = new FormData();
  formData.append("file", selectedFile);

  try {
    const res = await fetch("/predict", { method: "POST", body: formData });

    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.detail || `Request failed with status ${res.status}`);
    }

    const data = await res.json();
    renderResult(data);
  } catch (err) {
    showError(err.message || "Something went wrong running the prediction.");
  } finally {
    loadingEl.classList.add("hidden");
    predictBtn.disabled = false;
  }
});

function renderResult(data) {
  const isPneumonia = data.predicted_class === "PNEUMONIA";
  const labelClass = isPneumonia ? "label-pneumonia" : "label-normal";
  predictionHeadline.innerHTML =
    `Prediction: <span class="${labelClass}">${data.predicted_class}</span> ` +
    `<span style="color:var(--text-dim)">(${(data.confidence * 100).toFixed(1)}% confidence)</span>`;

  probBars.innerHTML = "";
  Object.entries(data.probabilities)
    .sort((a, b) => b[1] - a[1])
    .forEach(([label, prob]) => {
      const row = document.createElement("div");
      row.className = "prob-row";
      row.innerHTML = `
        <span>${label}</span>
        <div class="prob-track"><div class="prob-fill" style="width:${(prob * 100).toFixed(1)}%"></div></div>
        <span>${(prob * 100).toFixed(1)}%</span>
      `;
      probBars.appendChild(row);
    });

  originalImg.src = URL.createObjectURL(selectedFile);
  gradcamImg.src = `data:image/png;base64,${data.gradcam_overlay_base64}`;

  resultEl.classList.remove("hidden");
}

function showError(msg) {
  errorBox.textContent = msg;
  errorBox.classList.remove("hidden");
}

function hideError() {
  errorBox.classList.add("hidden");
}
