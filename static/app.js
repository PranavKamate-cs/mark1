const modeText = document.getElementById("modeText");
const stableGesture = document.getElementById("stableGesture");
const lastCommand = document.getElementById("lastCommand");
const statusText = document.getElementById("statusText");
const toolText = document.getElementById("toolText");
const colorText = document.getElementById("colorText");
const colorSwatch = document.getElementById("colorSwatch");
const brushText = document.getElementById("brushText");
const eraserText = document.getElementById("eraserText");
const rawGesture = document.getElementById("rawGesture");

async function refreshState() {
  try {
    const response = await fetch("/api/state", { cache: "no-store" });
    if (!response.ok) {
      throw new Error("State request failed");
    }

    const state = await response.json();
    modeText.textContent = state.mode;
    stableGesture.textContent = state.stableGesture;
    lastCommand.textContent = state.lastCommand;
    statusText.textContent = state.status;
    toolText.textContent = state.tool;
    colorText.textContent = state.color;
    colorSwatch.style.backgroundColor = state.colorHex;
    brushText.textContent = `${state.brushSize}px`;
    eraserText.textContent = `${state.eraserSize}px`;
    rawGesture.textContent = state.rawGesture;
  } catch (error) {
    statusText.textContent = "Unable to refresh app state.";
  }
}

refreshState();
window.setInterval(refreshState, 350);
