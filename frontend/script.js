/*=============================================
=============================================*/
// MODEL
/*=============================================
=============================================*/

let speakerDropdownItems = [];
let selectedDrySub = "full";
let selectedDspSlope = "24";

const knobsConfig = [
  {
    id: "knob-harmonics",
    label: "PERCEIVED SUB",
    container: ".block2-top-container",
    min: -15,
    max: 0,
    defaultVal: 60,
    unit: "dB"
  },
  {
    id: "knob-body",
    label: "KICK BODY",
    container: ".block2-top-container",
    min: 0,
    max: 12,
    defaultVal: 33,
    unit: "dB"
  }
];

let knobsState = {
  "knob-harmonics": 60,
  "knob-body": 33
};

const abxButtonsConfig = [
  { label: "A", className: "btn-a", id: "btn-a" },
  { label: "B", className: "btn-b", id: "btn-b" },
  { label: "C", className: "btn-c", id: "btn-c" },
  { label: "D", className: "btn-d", id: "btn-d" }
];


let currentPresetName = "Default";
let isPresetModified = false;
let currentPreset = {
  selectedSpeaker: "",
  activeAbx: "btn-a",
  knobs: {}
};

let presetsList = {};


/*=============================================
Web Audio Player (Model)
=============================================*/

let audioCtx = null;
let loadedAudioBuffer = null;
let audioSource = null;
let masterGain = null;
let isPlaying = false;

let loadedAudioFile = null;     
let serverAudioBlob = null;     
let serverAudioFilename = null;


/*=============================================
API / Backend State (Model)
=============================================*/

const API_BASE_URL = "http://127.0.0.1:8000";

let currentTrackId = null;     
let compensationTable = null;   
let currentCompareId = null; 
let compareBuffers = {};
let compareSource = null;

let dryBuffer = null;               
let harmonicsBuffer = null;  
let bypassedBuffer = null;  

let drySource = null;
let harmonicsSource = null;
let bypassedSource = null;

let dryGain = null;
let harmonicsGain = null;
let bypassedGain = null;
let shelfFilters = [];
let playbackMode = "none"; // "stems" | "local" | "none"




/*=============================================
=============================================*/
// CONTROLLER
/*=============================================
=============================================*/

/*=============================================
Presets Handlers (Controller)
=============================================*/

function initPresetControls() {
  const mainBtn = document.getElementById("preset-main-btn");
  if (mainBtn) mainBtn.onclick = togglePresetModal;

  const quickSaveBtn = document.getElementById("btn-quick-save");
  if (quickSaveBtn) quickSaveBtn.onclick = handleQuickSave;

  const deleteBtn = document.getElementById("btn-delete-preset");
  if (deleteBtn) deleteBtn.onclick = handleDeleteCurrentPreset;

  const closeModalBtn = document.getElementById("btn-close-modal");
  if (closeModalBtn) closeModalBtn.onclick = togglePresetModal;

  const saveNewBtn = document.getElementById("btn-save-new-preset");
  if (saveNewBtn) saveNewBtn.onclick = handleSaveNewPreset;

  initPresetDirtyListeners();
  loadAllPresetsFromDB();
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", initPresetControls);
} else {
  initPresetControls();
}

function initPresetDirtyListeners() {
  const ids = [
    "cutoff-slider",
    "excerpt-start",
    "excerpt-seconds",
    "volume-slider",
    "toggle-boomsound",
    "toggle-compensation",
    "dsp-cutoff",
    "dsp-drive",
    "dsp-balance",
    "dsp-threshold"
  ];

  ids.forEach(id => {
    const el = document.getElementById(id);
    if (!el) return;
    const eventName = el.type === "range" ? "input" : "change";
    el.addEventListener(eventName, markPresetAsModified);
  });
}


function markPresetAsModified() {
  if (!isPresetModified) {
    isPresetModified = true;
    updatePresetDisplayButton();
  }
}

function collectCurrentPresetData() {
  const dropBtn = document.querySelector("#speaker-dropdown-slot .dropbtn");
  const cutoffSlider = document.getElementById("cutoff-slider");
  const excerptStart = document.getElementById("excerpt-start");
  const excerptSeconds = document.getElementById("excerpt-seconds");
  const volSlider = document.getElementById("volume-slider");
  const boomToggle = document.getElementById("toggle-boomsound");
  const compToggle = document.getElementById("toggle-compensation");

  const dspCutoff = document.getElementById("dsp-cutoff");
  const dspDrive = document.getElementById("dsp-drive");
  const dspBalance = document.getElementById("dsp-balance");
  const dspThreshold = document.getElementById("dsp-threshold");

  return {
    selectedSpeaker: dropBtn ? dropBtn.innerText : "",
    cutoffHz: cutoffSlider ? parseInt(cutoffSlider.value, 10) : 80,
    excerptStart: excerptStart ? parseInt(excerptStart.value, 10) : 0,
    excerptSeconds: excerptSeconds ? parseInt(excerptSeconds.value, 10) : 20,
    drySub: selectedDrySub,
    volumeDb: volSlider ? parseFloat(volSlider.value) : 0,
    boomSoundOn: boomToggle ? boomToggle.checked : true,
    compensationOn: compToggle ? compToggle.checked : true,
    activeAbx: activeAbxButton,
    knobs: { ...knobsState },
    dsp: {
      fundamentalCutoff: dspCutoff ? parseInt(dspCutoff.value, 10) : 80,
      harmonicDrive: dspDrive ? parseInt(dspDrive.value, 10) : 50,
      evenOddBalance: dspBalance ? parseInt(dspBalance.value, 10) : 50,
      highPassSlope: selectedDspSlope,
      limitingThreshold: dspThreshold ? parseFloat(dspThreshold.value) : -1
    }
  };
}


function handleQuickSave() {
  if (
    currentPresetName.toLowerCase() === "default" ||
    currentPresetName === "Untitled..."
  ) {
    alert("You can't overwrite this Preset. Open the Preset Window and save the Preset with a new name!");
    return;
  }

  const presetData = collectCurrentPresetData();

  console.log(`Quick Preset Save "${currentPresetName}"`, presetData);
  writePresetToDB(currentPresetName, presetData);
  isPresetModified = false;
  updatePresetDisplayButton();
  showToast(`"${currentPresetName}" saved!`);
}

function handleSaveNewPreset() {
  const input = document.getElementById("preset-name-input");
  const presetName = input ? input.value.trim() : "";

  if (!presetName) {
    alert("Choose a valid Preset name!");
    return;
  }

  if (presetName.toLowerCase() === "default") {
    alert("You can't choose the name 'Default'. Type a new name!");
    return;
  }

  const newPresetData = collectCurrentPresetData();

  currentPresetName = presetName;
  isPresetModified = false;
  updatePresetDisplayButton();
  writePresetToDB(presetName, newPresetData);

  if (input) input.value = "";
  togglePresetModal();
  showToast(`"${presetName}" saved!`);
}

function handleDeleteCurrentPreset() {
  if (
    currentPresetName.toLowerCase() === "default" ||
    currentPresetName.toLowerCase() === "untitled..."
  ) {
    alert("You can't delete this Preset.");
    return;
  }

  if (confirm(`Are you sure you want to delete the "${currentPresetName}" Preset?`)) {
    deletePresetFromDB(currentPresetName);
  }
}

function applyPresetData(presetData) {
  // Speaker dropdown
  const dropBtn = document.querySelector("#speaker-dropdown-slot .dropbtn");
  if (dropBtn && presetData.selectedSpeaker) {
    dropBtn.innerText = presetData.selectedSpeaker;
  }

  // Block 1: cutoff & excerpt
  const cutoffSlider = document.getElementById("cutoff-slider");
  const cutoffLabel = document.getElementById("cutoff-label");
  if (cutoffSlider && presetData.cutoffHz !== undefined) {
    cutoffSlider.value = presetData.cutoffHz;
    if (cutoffLabel) cutoffLabel.innerText = `${presetData.cutoffHz} Hz`;
  }

  const excerptStart = document.getElementById("excerpt-start");
  if (excerptStart && presetData.excerptStart !== undefined) {
    excerptStart.value = presetData.excerptStart;
  }

  const excerptSeconds = document.getElementById("excerpt-seconds");
  if (excerptSeconds && presetData.excerptSeconds !== undefined) {
    excerptSeconds.value = presetData.excerptSeconds;
  }

  // Block 2: Dry Sub & Knobs
  if (presetData.drySub) {
    selectedDrySub = presetData.drySub;
    const drySubBtn = document.getElementById("dry-sub-btn");
    const matchingOption = document.querySelector(
      `#dry-sub-dropdown .dropdown-content a[data-value="${presetData.drySub}"]`
    );
    if (drySubBtn && matchingOption) {
      drySubBtn.innerText = matchingOption.innerText;
    }
  }

  if (presetData.knobs) {
    knobsState = { ...presetData.knobs };
    renderKnobs();
  }

  // Block 3: Volume & Toggles
  const volSlider = document.getElementById("volume-slider");
  const volLabel = document.getElementById("volume-label");
  if (volSlider && presetData.volumeDb !== undefined) {
    volSlider.value = presetData.volumeDb;
    if (volLabel) volLabel.innerText = `${presetData.volumeDb} dB`;
     if (typeof applyLiveAudioState === "function") {
       applyLiveAudioState(presetData.volumeDb);
     }
  }

  const boomToggle = document.getElementById("toggle-boomsound");
  if (boomToggle && presetData.boomSoundOn !== undefined) {
    boomToggle.checked = presetData.boomSoundOn;
  }

  const compToggle = document.getElementById("toggle-compensation");
  if (compToggle && presetData.compensationOn !== undefined) {
    compToggle.checked = presetData.compensationOn;
  }

  // Blind Test ABX selection
  activeAbxButton = presetData.activeAbx || "btn-a";
  if (typeof updateAbxActiveState === "function") {
    updateAbxActiveState();
  }

  // DSP Designer controls
  if (presetData.dsp) {
    const dspCutoff = document.getElementById("dsp-cutoff");
    const dspCutoffLabel = document.getElementById("dsp-cutoff-label");
    const dspDrive = document.getElementById("dsp-drive");
    const dspDriveLabel = document.getElementById("dsp-drive-label");
    const dspBalance = document.getElementById("dsp-balance");
    const dspBalanceLabel = document.getElementById("dsp-balance-label");
    const dspThreshold = document.getElementById("dsp-threshold");
    const dspThresholdLabel = document.getElementById("dsp-threshold-label");

    if (dspCutoff && presetData.dsp.fundamentalCutoff !== undefined) {
      dspCutoff.value = presetData.dsp.fundamentalCutoff;
      if (dspCutoffLabel) dspCutoffLabel.innerText = `${presetData.dsp.fundamentalCutoff} Hz`;
    }
    if (dspDrive && presetData.dsp.harmonicDrive !== undefined) {
      dspDrive.value = presetData.dsp.harmonicDrive;
      if (dspDriveLabel) dspDriveLabel.innerText = `${presetData.dsp.harmonicDrive}%`;
    }
    if (dspBalance && presetData.dsp.evenOddBalance !== undefined) {
      dspBalance.value = presetData.dsp.evenOddBalance;
      if (dspBalanceLabel) dspBalanceLabel.innerText = `${presetData.dsp.evenOddBalance}%`;
    }
    if (presetData.dsp.highPassSlope !== undefined) {
      selectedDspSlope = String(presetData.dsp.highPassSlope);
      const dspSlopeBtn = document.getElementById("dsp-slope-btn");
      const matchingSlope = document.querySelector(
        `#dsp-slope-dropdown .dropdown-content a[data-value="${selectedDspSlope}"]`
      );
      if (dspSlopeBtn && matchingSlope) {
        dspSlopeBtn.innerText = matchingSlope.innerText;
      }
    }
    if (dspThreshold && presetData.dsp.limitingThreshold !== undefined) {
      dspThreshold.value = presetData.dsp.limitingThreshold;
      if (dspThresholdLabel) dspThresholdLabel.innerText = `${presetData.dsp.limitingThreshold} dB`;
    }
  }
}


/*=============================================
Tabs Navigation (Controller)
=============================================*/

function initTabs() {
  const buttons = document.querySelectorAll(".tab-btn");
  const views = [
    "main-blocks-container",
    "blind-test-view",
    "dsp-designer-view",
    "how-it-works-view"
  ];

  buttons.forEach(btn => {
    btn.onclick = () => {
      const targetId = btn.dataset.target;

      if (targetId !== "blind-test-view") {
        stopComparePlayback();
      }

      views.forEach(id => {
        const el = document.getElementById(id);
        if (el) el.classList.toggle("hidden", id !== targetId);
      });
      buttons.forEach(b => b.classList.toggle("active", b === btn));
    };
  });
}


initTabs();


/*=============================================
Speaker Dropdown Menu (Controller)
=============================================*/

function speakerDropDownToggle(event) {
  event.stopPropagation();
  document.querySelectorAll(".dropdown-content").forEach(d => {
    if (d !== event.currentTarget.nextElementSibling) d.classList.remove("show");
  });
  event.currentTarget.nextElementSibling.classList.toggle("show");
}

function handleSpeakerSelect(event, itemText, btn) {
  event.preventDefault();
  console.log(`You selected the speaker: ${itemText}`);
  btn.innerText = itemText;
  markPresetAsModified();
}

window.onclick = function(event) {
  if (!event.target.matches(".dropbtn")) {
    document.querySelectorAll(".dropdown-content").forEach(d => d.classList.remove("show"));
  }
};

function createSpeakerDropdown() {
  const slot = document.querySelector("#speaker-dropdown-slot");
  if (!slot) return;

  slot.innerHTML = "";

  const dropdownDiv = document.createElement("div");
  dropdownDiv.classList.add("dropdown");

  const btn = document.createElement("button");
  btn.classList.add("dropbtn");
  btn.innerText = "Select your Speaker";
  btn.onclick = speakerDropDownToggle;

  const contentDiv = document.createElement("div");
  contentDiv.classList.add("dropdown-content");

  speakerDropdownItems.forEach(itemText => {
    const a = document.createElement("a");
    a.href = `#${itemText.toLowerCase().replace(/\s+/g, "")}`;
    a.innerText = itemText;

    a.onclick = function(e) {
      handleSpeakerSelect(e, itemText, btn);
    };

    contentDiv.appendChild(a);
  });

  dropdownDiv.appendChild(btn);
  dropdownDiv.appendChild(contentDiv);
  slot.appendChild(dropdownDiv);
}


/*=============================================
Dry Sub Dropdown Menu (Controller)
=============================================*/

function initDrySubDropdown() {
  const dropdown = document.getElementById("dry-sub-dropdown");
  const btn = document.getElementById("dry-sub-btn");
  if (!dropdown || !btn) return;

  dropdown.querySelectorAll(".dropdown-content a").forEach(a => {
    a.onclick = (e) => {
      e.preventDefault();
      selectedDrySub = a.dataset.value;
      btn.innerText = a.innerText;
      markPresetAsModified();
    };
  });
}

initDrySubDropdown();



/*=============================================
DSP Slope Dropdown Menu (Controller)
=============================================*/

function initDspSlopeDropdown() {
  const dropdown = document.getElementById("dsp-slope-dropdown");
  const btn = document.getElementById("dsp-slope-btn");
  if (!dropdown || !btn) return;

  dropdown.querySelectorAll(".dropdown-content a").forEach(a => {
    a.onclick = (e) => {
      e.preventDefault();
      selectedDspSlope = a.dataset.value;
      btn.innerText = a.innerText;
      markPresetAsModified();
    };
  });
}

initDspSlopeDropdown();



/*=============================================
Knobs (Controller)
=============================================*/

function initKnobInteraction(knobElement, indicatorElement, config) {
  let isDragging = false;
  let startY = 0;

  knobElement.onmousedown = function(event) {
    isDragging = true;
    startY = event.clientY;
    document.addEventListener("mousemove", onMouseMove);
    document.addEventListener("mouseup", onMouseUp);
  };

  function onMouseMove(event) {
    if (!isDragging) return;

    const deltaY = startY - event.clientY;
    let currentVal = knobsState[config.id] ?? 50;
    let currentAngle = (currentVal / 100) * 270 - 135;

    currentAngle += deltaY * 2;

    if (currentAngle < -135) currentAngle = -135;
    if (currentAngle > 135) currentAngle = 135;

    const normalizedValue = Math.round(((currentAngle + 135) / 270) * 100);

    // 1. Update the Model and mark as modified
    knobsState[config.id] = normalizedValue;
    markPresetAsModified();

    // 2. Update the View in real time while dragging
    renderSingleKnob(config.id, normalizedValue);

    startY = event.clientY;
  }

  function onMouseUp() {
    if (isDragging) {
      isDragging = false;
      document.removeEventListener("mousemove", onMouseMove);
      document.removeEventListener("mouseup", onMouseUp);
    }
  }
}


function knobValueToDb(id, normalizedVal) {
  const cfg = knobsConfig.find(k => k.id === id);
  if (!cfg) return normalizedVal;
  const db = cfg.min + ((normalizedVal ?? 50) / 100) * (cfg.max - cfg.min);
  return Number(db.toFixed(1));
}


function createKnob(config) {
  const container = document.createElement("div");
  container.classList.add("knob-container");

  const knob = document.createElement("div");
  knob.classList.add("knob");
  knob.id = config.id;

  const indicator = document.createElement("div");
  indicator.classList.add("knob-indicator");
  knob.appendChild(indicator);

  const label = document.createElement("span");
  label.classList.add("knob-label");
  label.innerText = config.label;

  const valueEl = document.createElement("span");
  valueEl.classList.add("knob-value");
  valueEl.id = `${config.id}-value`;

  container.appendChild(knob);
  container.appendChild(label);
  container.appendChild(valueEl);

  initKnobInteraction(knob, indicator, config);

  const targetContainer = document.querySelector(config.container);
  if (targetContainer) {
    targetContainer.appendChild(container);
  }
}


knobsConfig.forEach(createKnob);
renderKnobs();


/*=============================================
Player Controls (Controller)
=============================================*/

function initPlayerControls() {

  const cutoffSlider = document.getElementById("cutoff-slider");
  const cutoffLabel = document.getElementById("cutoff-label");
  if (cutoffSlider && cutoffLabel) {
    cutoffSlider.oninput = () => {
      cutoffLabel.innerText = `${cutoffSlider.value} Hz`;
    };
  }

  const dspCutoff = document.getElementById("dsp-cutoff");
  const dspCutoffLabel = document.getElementById("dsp-cutoff-label");
  if (dspCutoff && dspCutoffLabel) {
    dspCutoff.oninput = () => {
      dspCutoffLabel.innerText = `${dspCutoff.value} Hz`;
    };
  }

  const dspDrive = document.getElementById("dsp-drive");
  const dspDriveLabel = document.getElementById("dsp-drive-label");
  if (dspDrive && dspDriveLabel) {
    dspDrive.oninput = () => {
      dspDriveLabel.innerText = `${dspDrive.value}%`;
    };
  }

  const dspBalance = document.getElementById("dsp-balance");
  const dspBalanceLabel = document.getElementById("dsp-balance-label");
  if (dspBalance && dspBalanceLabel) {
    dspBalance.oninput = () => {
      dspBalanceLabel.innerText = `${dspBalance.value}%`;
    };
  }

  const dspThreshold = document.getElementById("dsp-threshold");
  const dspThresholdLabel = document.getElementById("dsp-threshold-label");
  if (dspThreshold && dspThresholdLabel) {
    dspThreshold.oninput = () => {
      dspThresholdLabel.innerText = `${dspThreshold.value} dB`;
    };
  }
}

initPlayerControls();



/*=============================================
ABX Buttons (Controller)
=============================================*/

let activeAbxButton = "btn-a";

function updateAbxActiveState() {
  document.querySelectorAll("#blind-abx-slot .modern-btn").forEach(btn => {
    btn.classList.toggle("active", btn.classList.contains(activeAbxButton));
  });
}

function stopComparePlayback() {
  if (compareSource) {
    try { compareSource.stop(); } catch (e) {}
    compareSource.disconnect();
    compareSource = null;
  }
}

function playCompareChoice(letter) {
  const buf = compareBuffers[letter];
  if (!buf) return;

  ensureAudioContext();
  stopPlayback();
  stopComparePlayback();

  compareSource = audioCtx.createBufferSource();
  compareSource.buffer = buf;
  compareSource.loop = true;
  compareSource.connect(audioCtx.destination);
  compareSource.start(audioCtx.currentTime);
}

function handleAbxClick(config) {
  activeAbxButton = config.className;
  updateAbxActiveState();
  markPresetAsModified();

  const letter = config.label.toUpperCase();
  if (currentCompareId && compareBuffers[letter]) {
    playCompareChoice(letter);
    const statusEl = document.getElementById("blind-test-status");
    if (statusEl) {
      statusEl.innerHTML = `Playing <strong>${letter}</strong> — click another letter to compare, or <strong>Vote Selected</strong>.`;
    }
  }
}

function createAbxButton(config) {
  const abxBtn = document.createElement("button");
  abxBtn.classList.add("modern-btn", config.className);
  abxBtn.id = config.id;
  abxBtn.innerText = config.label;

  abxBtn.onclick = function() {
    handleAbxClick(config);
  };

  const abxSlot = document.querySelector("#blind-abx-slot");
  if (abxSlot) {
    abxSlot.appendChild(abxBtn);
  }
}

abxButtonsConfig.forEach(createAbxButton);
updateAbxActiveState();


/*=============================================
Web Audio Player & Export (Controller)
=============================================*/

function ensureAudioContext() {
  if (!audioCtx) {
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  }
  if (audioCtx.state === "suspended") {
    audioCtx.resume();
  }
}

function hasRenderedStems() {
  return Boolean(dryBuffer && harmonicsBuffer);
}

function buildStemGraph() {
  masterGain = audioCtx.createGain();
  dryGain = audioCtx.createGain();
  harmonicsGain = audioCtx.createGain();
  bypassedGain = audioCtx.createGain();

  const shelf1 = audioCtx.createBiquadFilter();
  shelf1.type = "lowshelf";
  shelf1.frequency.value = 120;
  shelf1.gain.value = 0;

  const shelf2 = audioCtx.createBiquadFilter();
  shelf2.type = "lowshelf";
  shelf2.frequency.value = 350;
  shelf2.gain.value = 0;

  shelfFilters = [shelf1, shelf2];

  // dry + harmonicsGain * harmonics -> masterGain -> shelf1 -> shelf2 -> destination
  dryGain.connect(masterGain);
  harmonicsGain.connect(masterGain);
  masterGain.connect(shelf1);
  shelf1.connect(shelf2);
  shelf2.connect(audioCtx.destination);

  bypassedGain.connect(audioCtx.destination);
}

function interpolateCompensationRow(table, volumeDb) {
  const rows = table?.rows;
  if (!Array.isArray(rows) || rows.length === 0) {
    return {
      gain: Math.pow(10, volumeDb / 20),
      harmonics_gain: 1,
      shelves: []
    };
  }

  const clampedDb = Math.max(-60, Math.min(0, volumeDb));
  const idx = Math.min(Math.floor(-clampedDb), rows.length - 2);
  const a = rows[Math.max(0, idx)];
  const b = rows[Math.max(0, idx + 1)];
  const frac = a === b
    ? 0
    : Math.max(
        0,
        Math.min(
          1,
          (-clampedDb - Math.abs(a.volume_db ?? idx)) /
            Math.max(1e-6, Math.abs(a.volume_db ?? idx) - Math.abs(b.volume_db ?? idx + 1))
        )
      );
  const mix = (x, y) => x + (y - x) * frac;

  const shelvesA = Array.isArray(a.shelves) ? a.shelves : [];
  const shelvesB = Array.isArray(b.shelves) ? b.shelves : [];
  const shelfCount = Math.max(2, shelvesA.length, shelvesB.length);
  const shelves = [];

  for (let k = 0; k < shelfCount; k++) {
    const sa = shelvesA[k];
    const sb = shelvesB[k];
    const freq = sa?.frequency ?? sb?.frequency ?? (k === 0 ? 120 : 350);
    const gainDb = mix(sa?.gain_db ?? 0, sb?.gain_db ?? 0);
    shelves.push({ type: "lowshelf", frequency: freq, gain_db: gainDb });
  }

  return {
    gain: mix(a.gain ?? 1, b.gain ?? 1),
    harmonics_gain: mix(a.harmonics_gain ?? 1, b.harmonics_gain ?? 1),
    shelves
  };
}

function applyLiveAudioState(volumeDb = null) {
  const volSlider = document.getElementById("volume-slider");
  const db = volumeDb !== null ? volumeDb : (volSlider ? parseFloat(volSlider.value) : 0);

  const boomOn = document.getElementById("toggle-boomsound")?.checked ?? true;
  const compOn = document.getElementById("toggle-compensation")?.checked ?? true;

  if (playbackMode === "local") {
    setMasterVolume(db);
    drawCompensationCurve(db, null, false);
    return;
  }

  if (!audioCtx || !masterGain || !dryGain || !harmonicsGain || !bypassedGain) {
    drawCompensationCurve(db, compensationTable, compOn && boomOn);
    return;
  }

  const t = audioCtx.currentTime;
  const tc = 0.01;
  const row = interpolateCompensationRow(compensationTable, db);
  const linearFallback = Math.pow(10, db / 20);

  if (!boomOn) {
    dryGain.gain.setTargetAtTime(0, t, tc);
    harmonicsGain.gain.setTargetAtTime(0, t, tc);
    masterGain.gain.setTargetAtTime(0, t, tc);
    bypassedGain.gain.setTargetAtTime(linearFallback, t, tc);
    shelfFilters.forEach(node => node.gain.setTargetAtTime(0, t, tc));
    drawCompensationCurve(db, null, false);
    return;
  }

  bypassedGain.gain.setTargetAtTime(0, t, tc);
  dryGain.gain.setTargetAtTime(1, t, tc);

  if (compOn && compensationTable?.rows?.length) {
    masterGain.gain.setTargetAtTime(row.gain, t, tc);
    harmonicsGain.gain.setTargetAtTime(row.harmonics_gain, t, tc);
    shelfFilters.forEach((node, k) => {
      const s = row.shelves[k];
      if (s) {
        node.frequency.setTargetAtTime(s.frequency, t, tc);
        node.gain.setTargetAtTime(s.gain_db, t, tc);
      } else {
        node.gain.setTargetAtTime(0, t, tc);
      }
    });
    drawCompensationCurve(db, row, true);
  } else {
    masterGain.gain.setTargetAtTime(linearFallback, t, tc);
    harmonicsGain.gain.setTargetAtTime(1, t, tc);
    shelfFilters.forEach(node => node.gain.setTargetAtTime(0, t, tc));
    drawCompensationCurve(db, null, false);
  }
}

function setMasterVolume(volumeDb) {
  if (!audioCtx || !masterGain) return;
  const linearGain = Math.pow(10, volumeDb / 20);
  masterGain.gain.setTargetAtTime(linearGain, audioCtx.currentTime, 0.01);
}

function startPlayback() {
  ensureAudioContext();
  stopPlayback();

  if (hasRenderedStems()) {
    buildStemGraph();

    const startAt = audioCtx.currentTime + 0.02;
    drySource = audioCtx.createBufferSource();
    drySource.buffer = dryBuffer;
    drySource.loop = true;
    drySource.connect(dryGain);

    harmonicsSource = audioCtx.createBufferSource();
    harmonicsSource.buffer = harmonicsBuffer;
    harmonicsSource.loop = true;
    harmonicsSource.connect(harmonicsGain);

    if (bypassedBuffer) {
      bypassedSource = audioCtx.createBufferSource();
      bypassedSource.buffer = bypassedBuffer;
      bypassedSource.loop = true;
      bypassedSource.connect(bypassedGain);
    }

    playbackMode = "stems";
    applyLiveAudioState();

    drySource.start(startAt);
    harmonicsSource.start(startAt);
    if (bypassedSource) bypassedSource.start(startAt);

    isPlaying = true;
    const playBtn = document.getElementById("btn-play-toggle");
    if (playBtn) playBtn.innerText = "Stop";
    return;
  }

  if (!loadedAudioBuffer) {
    showToast("Load an audio file first!", "delete");
    return;
  }

  audioSource = audioCtx.createBufferSource();
  audioSource.buffer = loadedAudioBuffer;
  audioSource.loop = true;

  masterGain = audioCtx.createGain();
  audioSource.connect(masterGain);
  masterGain.connect(audioCtx.destination);

  playbackMode = "local";
  applyLiveAudioState();

  audioSource.start(audioCtx.currentTime);
  isPlaying = true;

  const playBtn = document.getElementById("btn-play-toggle");
  if (playBtn) playBtn.innerText = "Stop";
}

function stopPlayback() {
  [audioSource, drySource, harmonicsSource, bypassedSource].forEach(src => {
    if (!src) return;
    try { src.stop(); } catch (e) {}
    src.disconnect();
  });

  audioSource = null;
  drySource = null;
  harmonicsSource = null;
  bypassedSource = null;
  shelfFilters = [];
  playbackMode = "none";
  isPlaying = false;

  const playBtn = document.getElementById("btn-play-toggle");
  if (playBtn) playBtn.innerText = "Play";
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function handleExportAudio() {
  if (serverAudioBlob) {
    downloadBlob(serverAudioBlob, serverAudioFilename || "boomsound-processed.wav");
    showToast("Exported processed audio!", "save");
    return;
  }

  if (loadedAudioFile) {
    downloadBlob(loadedAudioFile, loadedAudioFile.name);
    showToast(`Exported: ${loadedAudioFile.name}`, "save");
    return;
  }

  showToast("Load an audio file first!", "delete");
}

function initWebAudioPlayer() {
  const fileInput = document.getElementById("track-file-input");
  if (fileInput) {
    fileInput.onchange = async () => {
      const file = fileInput.files[0];
      if (!file) return;

      loadedAudioFile = file;
      ensureAudioContext();
      const arrayBuffer = await file.arrayBuffer();
      loadedAudioBuffer = await audioCtx.decodeAudioData(arrayBuffer);
      showToast(`Loaded: ${file.name}`, "save");
    };
  }

  const playBtn = document.getElementById("btn-play-toggle");
  if (playBtn) {
    playBtn.onclick = () => {
      if (isPlaying) stopPlayback();
      else startPlayback();
    };
  }

  const volSlider = document.getElementById("volume-slider");
  const volLabel = document.getElementById("volume-label");
  if (volSlider) {
    volSlider.oninput = () => {
      const val = parseFloat(volSlider.value);
      if (volLabel) volLabel.innerText = `${val} dB`;
      applyLiveAudioState(val);
    };
  }

  const boomToggle = document.getElementById("toggle-boomsound");
  if (boomToggle) {
    boomToggle.addEventListener("change", () => applyLiveAudioState());
  }

  const compToggle = document.getElementById("toggle-compensation");
  if (compToggle) {
    compToggle.addEventListener("change", () => applyLiveAudioState());
  }
}

initWebAudioPlayer();



/*=============================================
=============================================*/
// VIEW
/*=============================================
=============================================*/

/*=============================================
Knobs (View)
=============================================*/

function renderSingleKnob(id, value) {
  const knobElement = document.getElementById(id);
  if (!knobElement) return;

  const indicator = knobElement.querySelector(".knob-indicator");
  if (indicator) {
    const angle = (value / 100) * 270 - 135;
    indicator.style.transform = `translateX(-50%) rotate(${angle}deg)`;
  }

  const valueEl = document.getElementById(`${id}-value`);
  if (valueEl) {
    const cfg = knobsConfig.find(k => k.id === id);
    const db = knobValueToDb(id, value);
    const sign = db > 0 ? "+" : "";
    valueEl.innerText = `${sign}${db} ${cfg?.unit || "dB"}`;
  }
}


function renderKnobs() {
  Object.keys(knobsState).forEach(id => {
    renderSingleKnob(id, knobsState[id]);
  });
}

/*=============================================
Presets (View)
=============================================*/

function togglePresetModal() {
  const modal = document.getElementById("preset-modal");
  if (modal) {
    modal.classList.toggle("hidden");
  }
}

function updatePresetDisplayButton() {
  const mainBtn = document.getElementById("preset-main-btn");
  if (mainBtn) {
    const modifiedSuffix = isPresetModified ? " *" : "";
    mainBtn.innerText = `Preset: ${currentPresetName}${modifiedSuffix}`;
  }
}

function renderPresetsListInModal() {
  const listContainer = document.getElementById("presets-list-container");
  if (!listContainer) return;

  listContainer.innerHTML = "";

  if (Object.keys(presetsList).length === 0) {
    listContainer.innerHTML = "<p style='color: #94a3b8; font-size: 12px; text-align: center; margin: 10px 0;'>No saved presets.</p>";
    return;
  }

  Object.keys(presetsList).forEach(presetName => {
    const loadBtn = document.createElement("button");
    loadBtn.classList.add("preset-load-item-btn");
    loadBtn.innerText = decodeURIComponent(presetName);
    loadBtn.onclick = function() {
      loadSpecificPreset(presetName);
      togglePresetModal();
    };

    listContainer.appendChild(loadBtn);
  });
}

let toastTimeout;

function showToast(message, type = "save") {
  const toast = document.getElementById("toast-banner");
  if (!toast) return;

  toast.innerText = message;
  toast.classList.remove("save", "delete");
  toast.classList.add(type);
  toast.classList.add("show");

  clearTimeout(toastTimeout);
  toastTimeout = setTimeout(() => {
    toast.classList.remove("show");
  }, 2500);
}


/*=============================================
Compensation Curve Canvas (View)
=============================================*/

function drawPlaceholderCurve() {
  const canvas = document.getElementById("comp-curve-canvas");
  if (!canvas) return;

  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  const pad = { top: 20, right: 16, bottom: 26, left: 36 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  // Background
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#1e293b";
  ctx.fillRect(0, 0, w, h);

  // Horizontal grid (dB)
  ctx.strokeStyle = "rgba(148, 163, 184, 0.18)";
  ctx.lineWidth = 1;
  ctx.font = "10px sans-serif";
  ctx.fillStyle = "#94a3b8";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";

  const dbLabels = [12, 6, 0, -6];
  dbLabels.forEach((db, i) => {
    const y = pad.top + (i / (dbLabels.length - 1)) * plotH;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(w - pad.right, y);
    ctx.stroke();
    ctx.fillText(`${db > 0 ? "+" : ""}${db}`, pad.left - 6, y);
  });

  // Vertical grid (Hz)
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  const hzLabels = ["20", "50", "100", "200", "500", "1k"];
  hzLabels.forEach((hz, i) => {
    const x = pad.left + (i / (hzLabels.length - 1)) * plotW;
    ctx.beginPath();
    ctx.moveTo(x, pad.top);
    ctx.lineTo(x, h - pad.bottom);
    ctx.stroke();
    ctx.fillText(hz, x, h - pad.bottom + 6);
  });

  // Flat 0 dB line (placeholder)
  const zeroY = pad.top + (2 / (dbLabels.length - 1)) * plotH;
  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.moveTo(pad.left, zeroY);
  ctx.lineTo(w - pad.right, zeroY);
  ctx.stroke();

  // Top-right label
  ctx.fillStyle = "rgba(203, 213, 225, 0.65)";
  ctx.textAlign = "right";
  ctx.textBaseline = "top";
  ctx.fillText("Compensation Curve (0 dB)", w - pad.right, 6);
}

function drawCompensationCurve() {
  drawPlaceholderCurve();
}



/*=============================================
=============================================*/
// DB
/*=============================================
=============================================*/

/*=============================================
Dropdown Menu (DB)
=============================================*/

const speakerDropdownUrl = "https://actam-project-sonica-default-rtdb.firebaseio.com/speakers.json";

function readspeakerDropdown() {
  fetch(speakerDropdownUrl)
    .then(answer => answer.json())
    .then(value => {
      speakerDropdownItems = value || [];
      createSpeakerDropdown();
    });
}

readspeakerDropdown();

/*=============================================
Presets Handlers (DB)
=============================================*/

const presetsUrl = "https://actam-project-sonica-default-rtdb.firebaseio.com/presets.json";

function writePresetToDB(presetName, presetData) {
  const specificPresetUrl = `https://actam-project-sonica-default-rtdb.firebaseio.com/presets/${encodeURIComponent(presetName)}.json`;

  fetch(specificPresetUrl, {
    method: "PUT",
    body: JSON.stringify(presetData)
  })
  .then(() => {
    console.log(`"${presetName}" Preset saved successfully to DB!`);
    loadAllPresetsFromDB();
  })
  .catch(error => {
    console.error("Error while saving the Preset:", error);
  });
}

function loadAllPresetsFromDB() {
  fetch(presetsUrl)
    .then(answer => answer.json())
    .then(value => {
      if (value) {
        presetsList = value;
      } else {
        presetsList = {};
      }
      renderPresetsListInModal();
    })
    .catch(error => {
      console.error("Error while loading the Presets List:", error);
    });
}

function loadSpecificPreset(presetName) {
  const presetData = presetsList[presetName] || presetsList[encodeURIComponent(presetName)];
  if (presetData) {
    currentPresetName = decodeURIComponent(presetName);
    isPresetModified = false;
    updatePresetDisplayButton();
    applyPresetData(presetData);
    console.log(`"${currentPresetName}" Preset loaded successfully!`);
  }
}

function deletePresetFromDB(presetName) {
  const specificPresetUrl = `https://actam-project-sonica-default-rtdb.firebaseio.com/presets/${encodeURIComponent(presetName)}.json`;

  fetch(specificPresetUrl, {
    method: "DELETE"
  })
  .then(() => {
    stopPlayback();
    console.log(`"${presetName}" Preset removed from DB!`);
    showToast(`"${presetName}" deleted!`, "delete");
    currentPresetName = "Untitled...";
    isPresetModified = false;
    updatePresetDisplayButton();
    loadAllPresetsFromDB();
  })
  .catch(error => {
    console.error("Error while deleting preset:", error);
  });
}


const blindVotesUrl = "https://actam-project-sonica-default-rtdb.firebaseio.com/blind_votes";

async function incrementBlindVoteInDB(methodKey) {
  if (!methodKey) return;
  const url = `${blindVotesUrl}/${encodeURIComponent(methodKey)}.json`;

  try {
    const res = await fetch(url);
    const currentCount = (await res.json()) || 0;
    const updatedCount = currentCount + 1;

    await fetch(url, {
      method: "PUT",
      body: JSON.stringify(updatedCount)
    });

    console.log(`Blind vote updated: ${methodKey} = ${updatedCount}`);
  } catch (err) {
    console.error("Error updating blind vote counter:", err);
  }
}


async function fetchBlindVotesFromDB() {
  try {
    const res = await fetch(`${blindVotesUrl}.json`);
    return (await res.json()) || {};
  } catch (err) {
    console.error("Error loading blind votes:", err);
    return {};
  }
}







/*=============================================
=============================================*/
// API (FastAPI Backend)
/*=============================================
=============================================*/

function buildBoomSoundSpec() {
  const harmonicsDb = -15 + ((knobsState["knob-harmonics"] ?? 50) / 100) * 15; // -15 .. 0 dB
  const bodyPeakDb = ((knobsState["knob-body"] ?? 50) / 100) * 12;             // 0 .. 12 dB
  const dryMode = selectedDrySub === "muted" ? "cut" : (selectedDrySub || "full");

  return {
    harmonics_gain_db: Number(harmonicsDb.toFixed(1)),
    body_peak_db: Number(bodyPeakDb.toFixed(1)),
    dry_bass_mode: dryMode
  };
}


// 1. POST /tracks — upload the audio file to the server
async function apiUploadTrack(file) {
  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch(`${API_BASE_URL}/tracks`, {
    method: "POST",
    body: formData
  });
  if (!res.ok) throw new Error(`Upload failed (${res.status})`);
  const data = await res.json();
  currentTrackId = data.track_id;
  return data;
}

// 2. GET /preset — fetch the default preset from the server
async function apiGetDefaultPreset() {
  const res = await fetch(`${API_BASE_URL}/preset`);
  if (!res.ok) throw new Error(`Preset fetch failed (${res.status})`);
  return await res.json();
}

// 3. POST /tracks/{id}/render — generate dry, harmonics, filtered original, and compensation table
async function apiRenderExcerpt() {
  stopPlayback();
  stopComparePlayback();

  if (!currentTrackId) {
    if (!loadedAudioFile) {
      showToast("Load an audio file first!", "delete");
      return;
    }
    showToast("Uploading track...", "save");
    await apiUploadTrack(loadedAudioFile);
  }


  const start = parseFloat(document.getElementById("excerpt-start")?.value || 0);
  const seconds = parseFloat(document.getElementById("excerpt-seconds")?.value || 20);
  const cutoffHz = Math.max(60, Math.min(250, parseInt(document.getElementById("cutoff-slider")?.value || "80", 10) || 80));


  showToast("Rendering excerpt...", "save");

  const res = await fetch(`${API_BASE_URL}/tracks/${currentTrackId}/render`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      start,
      seconds,
      speaker_cutoff_hz: cutoffHz,
      spec: buildBoomSoundSpec()
    })
  });
  if (!res.ok) throw new Error(`Render failed (${res.status})`);
  const data = await res.json();

  compensationTable = data.compensation || null;

  // Download and decode audio tracks for Web Audio
  ensureAudioContext();
  if (data.dry_url) {
    const buf = await (await fetch(`${API_BASE_URL}${data.dry_url}`)).arrayBuffer();
    dryBuffer = await audioCtx.decodeAudioData(buf);
  }
  if (data.harmonics_url) {
    const buf = await (await fetch(`${API_BASE_URL}${data.harmonics_url}`)).arrayBuffer();
    harmonicsBuffer = await audioCtx.decodeAudioData(buf);
  }
  if (data.original_cut_url) {
    const buf = await (await fetch(`${API_BASE_URL}${data.original_cut_url}`)).arrayBuffer();
    bypassedBuffer = await audioCtx.decodeAudioData(buf);
  }


  showToast("Render completed!", "save");
  return data;
}

// 4. POST /tracks/{id}/compare — prepare the A/B/C/D Blind Test
async function apiStartCompare() {
  if (!currentTrackId) {
    showToast("Render a track in the Player tab first!", "delete");
    return;
  }

  const start = parseFloat(document.getElementById("excerpt-start")?.value || 0);
  const seconds = parseFloat(document.getElementById("excerpt-seconds")?.value || 20);

  showToast("Preparing blind test...", "save");

  const res = await fetch(`${API_BASE_URL}/tracks/${currentTrackId}/compare`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      start,
      seconds,
      methods: ["original", "spectral", "hybrid", "bypassed"],
      blind: true
    })
  });
  if (!res.ok) throw new Error(`Compare failed (${res.status})`);
  const data = await res.json();
  currentCompareId = data.compare_id;
  compareBuffers = {};

  // Download and decode the 4 audio files returned by the server
  if (data.urls) {
    ensureAudioContext();
    await Promise.all(
      ["A", "B", "C", "D"].map(async letter => {
        const url = data.urls[letter];
        if (!url) return;
        const fullUrl = url.startsWith("http") ? url : `${API_BASE_URL}${url}`;
        const buf = await (await fetch(fullUrl)).arrayBuffer();
        compareBuffers[letter] = await audioCtx.decodeAudioData(buf);
      })
    );
  }

  const statusEl = document.getElementById("blind-test-status");
  if (statusEl) {
    statusEl.innerHTML = "Blind test ready! Click <strong>A</strong>, <strong>B</strong>, <strong>C</strong> or <strong>D</strong> to listen, then <strong>Vote Selected</strong>.";
  }
  showToast("Blind test started!", "save");
  return data;
}

// 5. POST /compare/{id}/votes — submit the Blind Test vote
async function apiSubmitVote() {
  if (!currentCompareId) {
    showToast("Start a blind test first!", "delete");
    return;
  }

  const letter = activeAbxButton.replace("btn-", "").toUpperCase(); // "A", "B", "C", or "D"
  const res = await fetch(`${API_BASE_URL}/compare/${currentCompareId}/votes`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ choice: letter })
  });
  if (!res.ok) throw new Error(`Vote failed (${res.status})`);
  const data = await res.json();

  // Save vote to Firebase first, then fetch updated totals
  let totals = {};
  if (data.mapping) {
    const votedMethod = data.mapping[letter];
    if (votedMethod) {
      await incrementBlindVoteInDB(votedMethod);
    }
    totals = await fetchBlindVotesFromDB();
  }

  const statusEl = document.getElementById("blind-test-status");
  if (statusEl) {
    let html = `Vote recorded for <strong>${letter}</strong>!`;

    const labels = {
      original: "Original",
      spectral: "Spectral Bass",
      hybrid: "Hybrid",
      bypassed: "Speaker Bypassed"
    };

    if (data.mapping) {
      const legendItems = ["A", "B", "C", "D"]
        .filter(k => data.mapping[k])
        .map(k => {
          const name = labels[data.mapping[k]] || data.mapping[k];
          const isVoted = k === letter ? " style='color:#10b981; font-weight:700;'" : "";
          return `<span${isVoted}><strong>${k}:</strong> ${name}</span>`;
        })
        .join(" &nbsp;|&nbsp; ");

      html += `<div class="blind-legend">${legendItems}</div>`;

      // Show total votes from DB only after voting
      const scoreItems = ["original", "spectral", "hybrid", "bypassed"]
        .map(key => `<span><strong>${labels[key]}:</strong> ${totals[key] || 0}</span>`)
        .join(" &nbsp;|&nbsp; ");

      html += `<div style="margin-top:8px; font-size:12px; color:#94a3b8;">Total votes &mdash; ${scoreItems}</div>`;
    }

    statusEl.innerHTML = html;
  }

  showToast(`Vote submitted: ${letter}`, "save");
  return data;
}




// 6. POST /tracks/{id}/export — export the processed audio from the server
async function apiExportTrack() {
  if (!currentTrackId) {
    // Fallback to the original file if there is no track_id yet
    handleExportAudio();
    return;
  }

  const volDb = parseFloat(document.getElementById("volume-slider")?.value || 0);
  showToast("Preparing export...", "save");

  const res = await fetch(`${API_BASE_URL}/tracks/${currentTrackId}/export`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      spec: buildBoomSoundSpec(),
      volume_db: volDb
    })
  });
  if (!res.ok) throw new Error(`Export failed (${res.status})`);
  const data = await res.json();

  if (data.file_url) {
    const fileRes = await fetch(`${API_BASE_URL}${data.file_url}`);
    serverAudioBlob = await fileRes.blob();
    serverAudioFilename = data.filename || "boomsound-processed.flac";
    handleExportAudio();
  }
}

// 7. POST /eq/design — design EQ / crossover in the DSP Designer
async function apiDesignEq(filtersPayload) {
  const res = await fetch(`${API_BASE_URL}/eq/design`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(filtersPayload)
  });
  if (!res.ok) throw new Error(`EQ design failed (${res.status})`);
  return await res.json();
}

/*=============================================
// Listeners (FastAPI Backend)
=============================================*/

function initApiListeners() {
  const renderBtn = document.getElementById("btn-render");
  if (renderBtn) {
    renderBtn.onclick = () => apiRenderExcerpt().catch(err => {
      console.error(err);
      showToast("Backend not reachable", "delete");
    });
  }

  const compareBtn = document.getElementById("btn-start-compare");
  if (compareBtn) {
    compareBtn.onclick = () => apiStartCompare().catch(err => {
      console.error(err);
      showToast("Backend not reachable", "delete");
    });
  }

  const voteBtn = document.getElementById("btn-submit-vote");
  if (voteBtn) {
    voteBtn.onclick = () => apiSubmitVote().catch(err => {
      console.error(err);
      showToast("Backend not reachable", "delete");
    });
  }

  const exportBtn = document.getElementById("btn-export");
  if (exportBtn) {
    exportBtn.onclick = () => apiExportTrack().catch(err => {
      console.error(err);
      handleExportAudio(); // local fallback if the server is down
    });
  }
}

initApiListeners();
