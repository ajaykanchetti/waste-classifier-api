/**
 * EcoSort AI - Web Dashboard Logic
 */

document.addEventListener('DOMContentLoaded', () => {
  // Global State
  let currentFile = null;
  let webcamStream = null;
  let scanHistory = [];

  // DOM Elements
  const dropzone = document.getElementById('dropzone');
  const fileInput = document.getElementById('fileInput');
  const browseBtn = document.getElementById('browseBtn');
  const previewBox = document.getElementById('previewBox');
  const imagePreview = document.getElementById('imagePreview');
  const removeImgBtn = document.getElementById('removeImgBtn');
  const dropzoneContent = document.getElementById('dropzoneContent');

  const classifyBtn = document.getElementById('classifyBtn');
  const classifyBtnText = document.getElementById('classifyBtnText');
  const classifySpinner = document.getElementById('classifySpinner');

  const emptyResults = document.getElementById('emptyResults');
  const resultContent = document.getElementById('resultContent');

  const toggleCamBtn = document.getElementById('toggleCamBtn');
  const webcamContainer = document.getElementById('webcamContainer');
  const webcamVideo = document.getElementById('webcamVideo');
  const webcamCanvas = document.getElementById('webcamCanvas');
  const captureCamBtn = document.getElementById('captureCamBtn');
  const closeCamBtn = document.getElementById('closeCamBtn');

  const presetChips = document.getElementById('presetChips');
  const historyGrid = document.getElementById('historyGrid');
  const clearHistoryBtn = document.getElementById('clearHistoryBtn');
  const emptyHistoryMsg = document.getElementById('emptyHistoryMsg');

  // Initialize System Info Status
  fetchSystemInfo();

  // Tab Navigation
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-content').forEach(c => c.classList.add('hidden'));

      btn.classList.add('active');
      const targetTab = document.getElementById(btn.dataset.tab);
      if (targetTab) targetTab.classList.remove('hidden');
    });
  });

  // File Upload Handlers
  browseBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    fileInput.click();
  });

  fileInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files[0]) {
      handleFileSelected(e.target.files[0]);
    }
  });

  // Drag & Drop Handlers
  ['dragenter', 'dragover'].forEach(eventName => {
    dropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      dropzone.classList.add('drag-over');
    });
  });

  ['dragleave', 'drop'].forEach(eventName => {
    dropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      dropzone.classList.remove('drag-over');
    });
  });

  dropzone.addEventListener('drop', (e) => {
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileSelected(e.dataTransfer.files[0]);
    }
  });

  removeImgBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    clearSelectedFile();
  });

  function handleFileSelected(file) {
    if (!file.type.startsWith('image/')) {
      alert('Please select an image file (JPG, PNG, WEBP).');
      return;
    }
    currentFile = file;

    const reader = new FileReader();
    reader.onload = (e) => {
      imagePreview.src = e.target.result;
      dropzoneContent.classList.add('hidden');
      previewBox.classList.remove('hidden');
      classifyBtn.disabled = false;
    };
    reader.readAsDataURL(file);
  }

  function clearSelectedFile() {
    currentFile = null;
    fileInput.value = '';
    imagePreview.src = '';
    previewBox.classList.add('hidden');
    dropzoneContent.classList.remove('hidden');
    classifyBtn.disabled = true;
  }

  // Quick Preset Sample Chips
  presetChips.querySelectorAll('.chip').forEach(chip => {
    chip.addEventListener('click', async () => {
      const sampleName = chip.dataset.sample;
      const sampleUrl = `/static/samples/${sampleName}`;

      try {
        const response = await fetch(sampleUrl);
        if (!response.ok) throw new Error('Sample image not found');
        const blob = await response.blob();
        const file = new File([blob], sampleName, { type: 'image/jpeg' });
        handleFileSelected(file);
        // Auto classify preset
        runClassification();
      } catch (err) {
        console.error('Failed to load preset sample:', err);
        alert('Could not load sample image.');
      }
    });
  });

  // Live Webcam Controls
  toggleCamBtn.addEventListener('click', async () => {
    try {
      webcamStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } });
      webcamVideo.srcObject = webcamStream;
      webcamContainer.classList.remove('hidden');
    } catch (err) {
      alert('Could not access webcam: ' + err.message);
    }
  });

  closeCamBtn.addEventListener('click', stopWebcam);

  captureCamBtn.addEventListener('click', () => {
    if (!webcamVideo.videoWidth) return;
    const vw = webcamVideo.videoWidth;
    const vh = webcamVideo.videoHeight;
    const size = Math.min(vw, vh);
    const startX = (vw - size) / 2;
    const startY = (vh - size) / 2;

    webcamCanvas.width = size;
    webcamCanvas.height = size;
    const ctx = webcamCanvas.getContext('2d');
    ctx.drawImage(webcamVideo, startX, startY, size, size, 0, 0, size, size);

    webcamCanvas.toBlob(blob => {
      const capturedFile = new File([blob], 'webcam_capture.jpg', { type: 'image/jpeg' });
      handleFileSelected(capturedFile);
      stopWebcam();
    }, 'image/jpeg');
  });

  function stopWebcam() {
    if (webcamStream) {
      webcamStream.getTracks().forEach(track => track.stop());
      webcamStream = null;
    }
    webcamContainer.classList.add('hidden');
  }

  // Classification API Trigger
  classifyBtn.addEventListener('click', runClassification);

  async function runClassification() {
    if (!currentFile) return;

    // Set Loading state
    classifyBtn.disabled = true;
    classifyBtnText.textContent = 'Classifying...';
    classifySpinner.classList.remove('hidden');

    const formData = new FormData();
    formData.append('file', currentFile);

    try {
      const response = await fetch('/api/predict', {
        method: 'POST',
        body: formData
      });

      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.detail || 'Classification failed.');
      }

      const result = await response.json();
      displayResult(result);
      addToHistory(result, imagePreview.src);
    } catch (err) {
      alert('Classification Error: ' + err.message);
    } finally {
      classifyBtn.disabled = false;
      classifyBtnText.textContent = 'Classify Waste';
      classifySpinner.classList.add('hidden');
    }
  }

  // Render Result Screen
  function displayResult(res) {
    emptyResults.classList.add('hidden');
    resultContent.classList.remove('hidden');

    const info = res.waste_info;

    // Icon & Header
    document.getElementById('categoryIcon').textContent = info.icon || '♻️';
    document.getElementById('categoryName').textContent = info.display_name;
    document.getElementById('categoryTypeTag').textContent = info.category;

    if (info.color_hex) {
      document.getElementById('categoryName').style.color = info.color_hex;
      document.getElementById('categoryTypeTag').style.borderColor = info.color_hex;
    }

    // Confidence
    document.getElementById('confidenceVal').textContent = res.confidence_percentage + '%';
    document.getElementById('confidenceFill').style.width = res.confidence_percentage + '%';

    // Bin Guideline
    document.getElementById('binName').textContent = info.bin_color;

    // Instructions
    const instList = document.getElementById('instructionsList');
    instList.innerHTML = '';
    (info.instructions || []).forEach(inst => {
      const li = document.createElement('li');
      li.textContent = inst;
      instList.appendChild(li);
    });

    // Eco tip
    document.getElementById('ecoTipText').textContent = info.eco_tip || 'Recycle responsibly!';

    // Probability breakdown list
    const probListContainer = document.getElementById('probabilityList');
    probListContainer.innerHTML = '';

    (res.probability_breakdown || []).forEach(item => {
      const row = document.createElement('div');
      row.className = 'prob-row';
      row.innerHTML = `
        <span class="prob-label">${item.display_name}</span>
        <div class="prob-track">
          <div class="prob-bar" style="width: ${item.percentage}%; background-color: ${getColorForClass(item.class_name)}"></div>
        </div>
        <span class="prob-percent">${item.percentage}%</span>
      `;
      probListContainer.appendChild(row);
    });

    // Meta footer
    document.getElementById('latencyText').textContent = `⚡ Inference: ${res.inference_time_ms}ms`;
    const fallbackNotice = document.getElementById('fallbackNotice');
    if (res.is_fallback) {
      fallbackNotice.classList.remove('hidden');
    } else {
      fallbackNotice.classList.add('hidden');
    }
  }

  function getColorForClass(className) {
    const map = {
      cardboard: '#f59e0b',
      glass: '#14b8a6',
      metal: '#94a3b8',
      paper: '#0284c7',
      plastic: '#eab308',
      trash: '#ef4444'
    };
    return map[className] || '#10b981';
  }

  // History Log
  function addToHistory(res, imgSrc) {
    if (emptyHistoryMsg) emptyHistoryMsg.classList.add('hidden');

    scanHistory.unshift({ res, imgSrc, time: new Date().toLocaleTimeString() });
    if (scanHistory.length > 8) scanHistory.pop();

    renderHistory();
  }

  function renderHistory() {
    historyGrid.innerHTML = '';
    if (scanHistory.length === 0) {
      historyGrid.innerHTML = '<p class="text-muted" id="emptyHistoryMsg">No recent scans in this session.</p>';
      return;
    }

    scanHistory.forEach(item => {
      const card = document.createElement('div');
      card.className = 'history-card';
      card.innerHTML = `
        <img src="${item.imgSrc}" class="history-thumb" alt="scan thumb">
        <div class="history-details">
          <span class="history-class">${item.res.predicted_class.toUpperCase()}</span>
          <span class="text-muted">${item.res.confidence_percentage}% • ${item.time}</span>
        </div>
      `;
      historyGrid.appendChild(card);
    });
  }

  clearHistoryBtn.addEventListener('click', () => {
    scanHistory = [];
    renderHistory();
  });

  // Batch Mode Handlers
  const batchBrowseBtn = document.getElementById('batchBrowseBtn');
  const batchFileInput = document.getElementById('batchFileInput');
  const batchDropzone = document.getElementById('batchDropzone');
  const batchSummary = document.getElementById('batchSummary');
  const batchGallery = document.getElementById('batchGallery');
  const summaryStatGrid = document.getElementById('summaryStatGrid');

  batchBrowseBtn.addEventListener('click', () => batchFileInput.click());

  batchFileInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files.length) {
      handleBatchUpload(Array.from(e.target.files));
    }
  });

  async function handleBatchUpload(files) {
    const formData = new FormData();
    files.forEach(f => formData.append('files', f));

    batchSummary.classList.remove('hidden');
    batchGallery.innerHTML = '<p class="text-muted">Classifying batch images...</p>';

    try {
      const response = await fetch('/api/predict-batch', {
        method: 'POST',
        body: formData
      });
      const data = await response.json();
      renderBatchResults(data.results, files);
    } catch (err) {
      batchGallery.innerHTML = `<p class="text-danger">Batch error: ${err.message}</p>`;
    }
  }

  function renderBatchResults(results, files) {
    batchGallery.innerHTML = '';
    const classCounts = {};

    results.forEach((res, index) => {
      const file = files[index];
      const card = document.createElement('div');
      card.className = 'batch-item-card';

      if (res.error) {
        card.innerHTML = `<p class="text-danger">${res.filename}: ${res.error}</p>`;
      } else {
        const cls = res.predicted_class;
        classCounts[cls] = (classCounts[cls] || 0) + 1;
        const imgUrl = file ? URL.createObjectURL(file) : '';

        card.innerHTML = `
          <img src="${imgUrl}" alt="${res.filename}">
          <strong style="color: ${getColorForClass(cls)}">${cls.toUpperCase()}</strong>
          <div class="text-muted" style="font-size: 0.8rem">${res.confidence_percentage}% confidence</div>
        `;
      }
      batchGallery.appendChild(card);
    });

    // Render stats
    summaryStatGrid.innerHTML = `
      <div class="batch-stat-box">
        <strong>Total Items: ${results.length}</strong>
      </div>
    `;
  }

  // System info badge
  async function fetchSystemInfo() {
    try {
      const res = await fetch('/api/info');
      if (res.ok) {
        const data = await res.json();
        const badgeText = document.getElementById('modelDeviceText');
        if (badgeText && data.model_info) {
          badgeText.textContent = `AI System Active (${data.model_info.device.toUpperCase()})`;
        }
      }
    } catch (e) {
      console.log('System info fetch skipped');
    }
  }
});
