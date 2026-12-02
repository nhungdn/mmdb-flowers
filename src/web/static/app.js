(() => {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const dropPlaceholder = document.getElementById("dropPlaceholder");
  const queryPreviewWrap = document.getElementById("queryPreviewWrap");
  const queryPreviewImg = document.getElementById("queryPreviewImg");
  const queryFilename = document.getElementById("queryFilename");
  const changeImgBtn = document.getElementById("changeImgBtn");
  const searchBtn = document.getElementById("searchBtn");

  const diagCard = document.getElementById("diagCard");
  const segPreviewImg = document.getElementById("segPreviewImg");
  const diagStats = document.getElementById("diagStats");

  const dbStatsText = document.getElementById("dbStatsText");
  const latencyBadge = document.getElementById("latencyBadge");
  const resultSubtitle = document.getElementById("resultSubtitle");
  const errorBanner = document.getElementById("errorBanner");
  const loadingState = document.getElementById("loadingState");
  const emptyState = document.getElementById("emptyState");
  const resultsGrid = document.getElementById("resultsGrid");

  const intermediatePanel = document.getElementById("intermediatePanel");
  const featureCards = document.getElementById("featureCards");
  const simTableBody = document.getElementById("simTableBody");

  const imageModal = document.getElementById("imageModal");
  const modalBackdrop = document.getElementById("modalBackdrop");
  const modalClose = document.getElementById("modalClose");
  const modalImg = document.getElementById("modalImg");
  const modalCaption = document.getElementById("modalCaption");

  let selectedFile = null;

  function showError(msg) {
    errorBanner.textContent = msg;
    errorBanner.classList.remove("hidden");
  }

  function clearError() {
    errorBanner.classList.add("hidden");
    errorBanner.textContent = "";
  }

  function setLoading(isLoading) {
    loadingState.classList.toggle("hidden", !isLoading);
    if (isLoading) {
      emptyState.classList.add("hidden");
      resultsGrid.classList.add("hidden");
      intermediatePanel.classList.add("hidden");
      clearError();
    }
  }

  function setSelectedFile(file) {
    if (!file) return;
    selectedFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
      queryPreviewImg.src = e.target.result;
      queryFilename.textContent = file.name;
      dropPlaceholder.classList.add("hidden");
      queryPreviewWrap.classList.remove("hidden");
      searchBtn.disabled = false;
    };
    reader.readAsDataURL(file);
  }

  function openModal(url, caption) {
    modalImg.src = url;
    modalCaption.textContent = caption;
    imageModal.classList.remove("hidden");
  }

  function closeModal() {
    imageModal.classList.add("hidden");
  }

  modalBackdrop.addEventListener("click", closeModal);
  modalClose.addEventListener("click", closeModal);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeModal();
  });

  dropzone.addEventListener("click", (e) => {
    if (e.target === changeImgBtn) return;
    fileInput.click();
  });
  changeImgBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      setSelectedFile(fileInput.files[0]);
    }
  });
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("dragover");
  });
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      setSelectedFile(e.dataTransfer.files[0]);
    }
  });

  function renderResults(data) {
    const inter = data.intermediate;

    // 1. Tiền xử lý & phân vùng đồng tâm
    if (inter.preview_base64) {
      segPreviewImg.src = inter.preview_base64;
      diagStats.innerHTML = `
        <div>Ảnh gốc: <strong>${inter.original_width} × ${inter.original_height} px</strong></div>
        <div>Diện tích A: <strong>${inter.flower_area_px.toLocaleString("vi-VN")} px</strong></div>
        <div>Tâm M<sub>in</sub> / Cánh M<sub>out</sub>: <strong>${inter.center_area_px.toLocaleString("vi-VN")} / ${inter.petal_area_px.toLocaleString("vi-VN")}</strong></div>
        <div>Trọng tâm: <strong>(${inter.centroid[0]}, ${inter.centroid[1]})</strong></div>
        <div>Bán kính R<sub>max</sub>: <strong>${inter.r_max} px</strong></div>
      `;
      diagCard.classList.remove("hidden");
    }

    latencyBadge.textContent =
      `Tổng: ${inter.total_ms.toFixed(0)} ms · Trích đặc trưng: ${inter.extract_ms.toFixed(0)} ms · HNSW: ${inter.db_search_ms.toFixed(1)} ms`;
    latencyBadge.classList.remove("hidden");
    resultSubtitle.textContent =
      `Truy vấn: ${data.query_filename} — Top ${data.results.length} ảnh giống nhất (xếp giảm dần)`;

    // 2. Top-5 thẻ kết quả
    resultsGrid.innerHTML = "";
    data.results.forEach((item) => {
      const card = document.createElement("article");
      card.className = `result-card${item.rank === 1 ? " rank-1" : ""}`;
      card.innerHTML = `
        <div class="result-thumb">
          <img src="${item.image_url}" alt="${item.name_vi}" loading="lazy" />
          <span class="rank-badge">#${item.rank}</span>
          <span class="score-badge">${item.similarity_pct.toFixed(1)}%</span>
        </div>
        <div class="result-body">
          <div class="species-vi">${item.name_vi}</div>
          <div class="species-sub">${item.name_en}</div>
          <div class="file-meta">${item.file_name}</div>
          <div class="bars">
            <div class="bar-row">
              <span>Màu sắc</span>
              <div class="bar-track"><div class="bar-fill color" style="width:${item.color_pct}%"></div></div>
              <span class="bar-val">${item.color_pct.toFixed(0)}%</span>
            </div>
            <div class="bar-row">
              <span>Kết cấu</span>
              <div class="bar-track"><div class="bar-fill texture" style="width:${item.texture_pct}%"></div></div>
              <span class="bar-val">${item.texture_pct.toFixed(0)}%</span>
            </div>
            <div class="bar-row">
              <span>Hình dạng</span>
              <div class="bar-track"><div class="bar-fill shape" style="width:${item.shape_pct}%"></div></div>
              <span class="bar-val">${item.shape_pct.toFixed(0)}%</span>
            </div>
          </div>
        </div>
      `;
      card.querySelector(".result-thumb").addEventListener("click", () => {
        openModal(
          item.image_url,
          `Top #${item.rank} — ${item.name_vi} (${item.name_en}) · Độ tương đồng: ${item.similarity_pct.toFixed(2)}% (cos=${item.similarity.toFixed(4)})`
        );
      });
      resultsGrid.appendChild(card);
    });

    // 3. Kết quả trung gian (Yêu cầu 4b)
    const c = inter.color_summary;
    const t = inter.texture_summary;
    const s = inter.shape_summary;
    const norms = inter.normalized_group_norms;

    featureCards.innerHTML = `
      <div class="feat-card">
        <h4>Bộ 1: Màu sắc (41 chiều)</h4>
        <ul>
          <li>Sắc độ tâm M<sub>in</sub>: <strong>${c.dominant_hue_center} (${(c.dominant_hue_center_ratio * 100).toFixed(1)}%)</strong></li>
          <li>Sắc độ cánh M<sub>out</sub>: <strong>${c.dominant_hue_petal} (${(c.dominant_hue_petal_ratio * 100).toFixed(1)}%)</strong></li>
          <li>Tương phản tâm–cánh ΔE: <strong>${c.color_contrast_in_out.toFixed(4)}</strong></li>
          <li>Chuẩn L2 sau chuẩn hóa: <strong>${norms.color.toFixed(4)}</strong></li>
        </ul>
      </div>
      <div class="feat-card">
        <h4>Bộ 2: Kết cấu (28 chiều)</h4>
        <ul>
          <li>LBP bin 9 (tâm / cánh): <strong>${t.lbp_in_nonuniform_bin9} / ${t.lbp_out_nonuniform_bin9}</strong></li>
          <li>GLCM tâm (C / E / H / Ent): <strong>${t.glcm_in.contrast} / ${t.glcm_in.energy} / ${t.glcm_in.homogeneity} / ${t.glcm_in.entropy}</strong></li>
          <li>GLCM cánh (C / E / H / Ent): <strong>${t.glcm_out.contrast} / ${t.glcm_out.energy} / ${t.glcm_out.homogeneity} / ${t.glcm_out.entropy}</strong></li>
          <li>Chuẩn L2 sau chuẩn hóa: <strong>${norms.texture.toFixed(4)}</strong></li>
        </ul>
      </div>
      <div class="feat-card">
        <h4>Bộ 3: Hình dạng (13 chiều)</h4>
        <ul>
          <li>C / S<sub>shape</sub> / e: <strong>${s.circularity} / ${s.solidity} / ${s.eccentricity}</strong></li>
          <li>Số đỉnh cánh N<sub>peaks</sub>: <strong>${s.petal_peaks}</strong> · σ<sub>d</sub>: <strong>${s.radial_std}</strong></li>
          <li>Fourier |F<sub>1</sub>..F<sub>4</sub>|: <strong>${s.fourier_magnitudes.slice(0, 4).join(", ")}</strong></li>
          <li>Chuẩn L2 sau chuẩn hóa: <strong>${norms.shape.toFixed(4)}</strong></li>
        </ul>
      </div>
    `;

    simTableBody.innerHTML = data.results
      .map(
        (r) => `
        <tr>
          <td><strong>#${r.rank}</strong></td>
          <td><code>${r.file_name}</code></td>
          <td>${r.name_vi}</td>
          <td class="num">${r.color_similarity.toFixed(4)}</td>
          <td class="num">${r.texture_similarity.toFixed(4)}</td>
          <td class="num">${r.shape_similarity.toFixed(4)}</td>
          <td class="num">${r.cosine_distance.toFixed(4)}</td>
          <td class="num"><strong>${r.similarity.toFixed(4)} (${r.similarity_pct.toFixed(1)}%)</strong></td>
        </tr>`
      )
      .join("");

    emptyState.classList.add("hidden");
    resultsGrid.classList.remove("hidden");
    intermediatePanel.classList.remove("hidden");
  }

  searchBtn.addEventListener("click", async () => {
    if (!selectedFile) return;
    setLoading(true);
    try {
      const fd = new FormData();
      fd.append("file", selectedFile);
      fd.append("top_k", "5");

      const res = await fetch("/api/search", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Truy vấn thất bại.");
      }
      renderResults(data);
    } catch (err) {
      showError(err.message);
    } finally {
      setLoading(false);
    }
  });

  async function loadStats() {
    try {
      const res = await fetch("/api/stats");
      const st = await res.json();
      if (!res.ok) throw new Error();
      dbStatsText.textContent =
        `PostgreSQL + pgvector ${st.pgvector_version} · ${st.species_count} loài · ${st.images_count.toLocaleString("vi-VN")} ảnh`;
    } catch {
      dbStatsText.textContent = "Không kết nối được PostgreSQL";
    }
  }

  loadStats();
})();
