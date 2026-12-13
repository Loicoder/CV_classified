const form = document.querySelector("#upload-form");
const fileInput = document.querySelector("#cv-file");
const dropzone = document.querySelector("#dropzone");
const submitButton = document.querySelector("#submit-button");
const buttonLabel = document.querySelector("#button-label");
const formMessage = document.querySelector("#form-message");
const results = document.querySelector("#results");
const API_URL = "http://127.0.0.1:8000/api/predict";
const maxFileSize = 10 * 1024 * 1024;
const supportedExtensions = new Set(["pdf", "docx", "png", "jpg", "jpeg"]);
const roleNames = {
  Developer: "Lập trình viên",
  Business_Analyst: "Chuyên viên phân tích nghiệp vụ",
  Quality_Assurance: "Chuyên viên kiểm thử phần mềm",
  UIUX_Designer: "Nhà thiết kế UI/UX",
};

function setMessage(message, isError = false) {
  formMessage.textContent = message;
  formMessage.classList.toggle("is-error", isError);
}

function selectedFile() {
  return fileInput.files && fileInput.files.length ? fileInput.files[0] : null;
}

function validateFile(file) {
  if (!file) return "Vui lòng chọn tệp CV.";
  const extension = file.name.split(".").pop().toLowerCase();
  if (!supportedExtensions.has(extension)) {
    return "Định dạng chưa được hỗ trợ. Hãy chọn PDF, DOCX hoặc ảnh JPG/PNG.";
  }
  if (file.size > maxFileSize) return "Tệp CV vượt quá giới hạn 10 MB.";
  if (file.size === 0) return "Tệp CV đang trống.";
  return "";
}

function renderChips(container, items, emptyMessage) {
  container.replaceChildren();
  if (!Array.isArray(items) || items.length === 0) {
    const empty = document.createElement("p");
    empty.className = "empty-note";
    empty.textContent = emptyMessage;
    container.append(empty);
    return;
  }

  for (const item of items) {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.textContent = item;
    container.append(chip);
  }
}

function appendList(parent, title, values) {
  const section = document.createElement("div");
  section.className = "path-detail";
  const heading = document.createElement("h5");
  heading.textContent = title;
  section.append(heading);

  if (!Array.isArray(values) || values.length === 0) {
    const empty = document.createElement("p");
    empty.className = "empty-note";
    empty.textContent = "Chưa có gợi ý.";
    section.append(empty);
  } else {
    const list = document.createElement("ul");
    for (const value of values) {
      const item = document.createElement("li");
      item.textContent = value;
      list.append(item);
    }
    section.append(list);
  }
  parent.append(section);
}

function renderCareerPaths(careerPaths) {
  const container = document.querySelector("#career-paths");
  container.replaceChildren();
  const groups = [
    ["specialization", "Chuyên sâu"],
    ["transition", "Chuyển hướng"],
  ];
  let count = 0;

  for (const [key, label] of groups) {
    for (const path of careerPaths?.[key] || []) {
      count += 1;
      const card = document.createElement("article");
      card.className = "path-card";

      const header = document.createElement("div");
      header.className = "path-header";
      const title = document.createElement("h4");
      title.textContent = path.target_role || "Hướng phát triển";
      const badge = document.createElement("span");
      badge.className = "path-badge";
      badge.textContent = label;
      header.append(title, badge);
      card.append(header);

      if (path.description) {
        const description = document.createElement("p");
        description.className = "path-description";
        description.textContent = path.description;
        card.append(description);
      }

      if (typeof path.score_percent === "number") {
        const score = document.createElement("p");
        score.className = "path-score";
        score.textContent = `Mức độ phù hợp kỹ năng: ${path.score_percent}%`;
        card.append(score);
      }

      appendList(card, "Kỹ năng còn thiếu", path.missing_skills);
      appendList(card, "Lộ trình gợi ý", path.learning_path);
      container.append(card);
    }
  }

  if (count === 0) {
    const empty = document.createElement("p");
    empty.className = "empty-note";
    empty.textContent = "Chưa có hướng phát triển phù hợp được tìm thấy.";
    container.append(empty);
  }
}

function renderResult(data) {
  document.querySelector("#predicted-role").textContent =
    roleNames[data.predicted_role] || data.predicted_role || "Chưa xác định";
  document.querySelector("#result-file").textContent = data.cv_file || "";
  renderChips(
    document.querySelector("#top-skills"),
    data.top_skills,
    "Chưa tìm thấy kỹ năng nổi bật.",
  );
  renderChips(
    document.querySelector("#recommended-skills"),
    data.recommended_skills,
    "Hồ sơ đã có các kỹ năng được đề xuất.",
  );
  renderCareerPaths(data.career_paths || {});
  results.hidden = false;
  results.scrollIntoView({ behavior: "smooth", block: "start" });
}

fileInput.addEventListener("change", () => {
  const file = selectedFile();
  document.querySelector("#file-name").textContent =
    file ? file.name : "Kéo thả CV vào đây";
  const fileHint = document.querySelector("#file-hint");
  const hintAction = document.createElement("span");
  hintAction.textContent = file ? "chọn tệp khác" : "chọn tệp từ thiết bị";
  fileHint.replaceChildren(file ? "Nhấn để " : "hoặc ", hintAction);
  setMessage(file ? validateFile(file) : "");
  results.hidden = true;
});

for (const eventName of ["dragenter", "dragover"]) {
  dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropzone.classList.add("is-dragging");
  });
}

for (const eventName of ["dragleave", "drop"]) {
  dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropzone.classList.remove("is-dragging");
  });
}

dropzone.addEventListener("drop", (event) => {
  const file = event.dataTransfer.files[0];
  if (!file) return;
  const transfer = new DataTransfer();
  transfer.items.add(file);
  fileInput.files = transfer.files;
  fileInput.dispatchEvent(new Event("change", { bubbles: true }));
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = selectedFile();
  const validationMessage = validateFile(file);
  if (validationMessage) {
    setMessage(validationMessage, true);
    return;
  }
  if (!API_URL) {
    setMessage("Chưa cấu hình API nhận CV. Hãy đặt API_URL trong src/web/app.js.", true);
    return;
  }

  const formData = new FormData();
  formData.append("cv", file, file.name);
  submitButton.disabled = true;
  buttonLabel.textContent = "Đang phân tích CV...";
  setMessage("Đang tải CV lên và phân tích hồ sơ của bạn.");
  results.hidden = true;

  try {
    const response = await fetch(API_URL, {
      method: "POST",
      body: formData,
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || data.error || "Không thể phân tích CV.");
    }
    renderResult(data);
    setMessage("Phân tích CV hoàn tất.");
  } catch (error) {
    setMessage(error.message || "Không thể kết nối tới máy chủ.", true);
  } finally {
    submitButton.disabled = false;
    buttonLabel.textContent = "Phân tích CV miễn phí";
  }
});
