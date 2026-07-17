/**
 * script.js
 * ---------
 * Frontend behavior for the Predictive Credit Risk Engine.
 *
 * Responsibilities:
 *   - Validate the application form client-side before sending it.
 *   - Submit the form data to POST /predict via fetch() and render the
 *     JSON response without a page reload.
 *   - Drive the loading state on the submit button and the empty /
 *     result / error states of the result panel.
 *   - Check GET /health on load so the header shows whether a trained
 *     model is actually available.
 *
 * This file does not implement any machine learning logic itself; it is
 * a thin client for the existing /predict endpoint in app.py.
 */

(() => {
  "use strict";

  const form = document.getElementById("riskForm");
  const submitBtn = document.getElementById("submitBtn");
  const resetBtn = document.getElementById("resetBtn");
  const formError = document.getElementById("formError");

  const resultPanel = document.getElementById("resultPanel");
  const resultEmpty = document.getElementById("resultEmpty");
  const resultContent = document.getElementById("resultContent");
  const resultErrorBox = document.getElementById("resultErrorBox");
  const resultErrorText = document.getElementById("resultErrorText");

  const resultVerdict = document.getElementById("resultVerdict");
  const gaugeFill = document.getElementById("gaugeFill");
  const gaugeValue = document.getElementById("gaugeValue");
  const probGood = document.getElementById("probGood");
  const probBad = document.getElementById("probBad");
  const modelUsed = document.getElementById("modelUsed");
  const resultNote = document.getElementById("resultNote");

  const statusDot = document.getElementById("statusDot");
  const statusText = document.getElementById("statusText");

  const NUMERIC_FIELDS = new Set([
    "age",
    "duration_months",
    "credit_amount",
    "installment_rate",
    "residence_since",
    "existing_credits_count",
    "num_dependents",
  ]);

  // --- Gauge setup: measure the real arc length once, up front, so the
  // fill percentage is geometrically accurate regardless of the exact
  // path coordinates used in the SVG markup. ---
  const GAUGE_LENGTH = gaugeFill.getTotalLength();
  gaugeFill.style.strokeDasharray = String(GAUGE_LENGTH);
  gaugeFill.style.strokeDashoffset = String(GAUGE_LENGTH);

  /** Check server/model readiness and reflect it in the top bar. */
  async function checkHealth() {
    try {
      const response = await fetch("/health");
      const data = await response.json();
      if (data.model_available) {
        statusDot.classList.add("is-ready");
        statusText.textContent = "Model ready";
      } else {
        statusDot.classList.add("is-error");
        statusText.textContent = "No trained model found";
      }
    } catch (err) {
      statusDot.classList.add("is-error");
      statusText.textContent = "Server unreachable";
    }
  }

  /** Collect and lightly validate all form values, returning {values, errors}. */
  function collectFormData() {
    const formData = new FormData(form);
    const values = {};
    const errors = [];

    for (const [key, rawValue] of formData.entries()) {
      const trimmed = String(rawValue).trim();

      if (trimmed === "") {
        errors.push(`Please provide a value for "${key.replace(/_/g, " ")}".`);
        continue;
      }

      if (NUMERIC_FIELDS.has(key)) {
        const numericValue = Number(trimmed);
        if (Number.isNaN(numericValue)) {
          errors.push(`"${key.replace(/_/g, " ")}" must be a number.`);
          continue;
        }
        const input = document.getElementById(key);
        if (input) {
          const min = input.min !== "" ? Number(input.min) : null;
          const max = input.max !== "" ? Number(input.max) : null;
          if (min !== null && numericValue < min) {
            errors.push(`"${key.replace(/_/g, " ")}" must be at least ${min}.`);
          }
          if (max !== null && numericValue > max) {
            errors.push(`"${key.replace(/_/g, " ")}" must be at most ${max}.`);
          }
        }
        values[key] = numericValue;
      } else {
        values[key] = trimmed;
      }
    }

    return { values, errors };
  }

  function showFormError(message) {
    formError.textContent = message;
    formError.hidden = false;
  }

  function clearFormError() {
    formError.hidden = true;
    formError.textContent = "";
  }

  function setLoading(isLoading) {
    submitBtn.disabled = isLoading;
    submitBtn.classList.toggle("is-loading", isLoading);
  }

  function resetResultPanel() {
    resultPanel.classList.remove("is-good", "is-bad");
    resultContent.hidden = true;
    resultErrorBox.hidden = true;
    resultEmpty.hidden = false;
    gaugeFill.style.strokeDashoffset = String(GAUGE_LENGTH);
    gaugeValue.textContent = "0%";
  }

  function showResultError(message) {
    resultPanel.classList.remove("is-good", "is-bad");
    resultEmpty.hidden = true;
    resultContent.hidden = true;
    resultErrorBox.hidden = false;
    resultErrorText.textContent = message;
  }

  function renderResult(data) {
    const isGood = data.prediction === "Good Credit Risk";

    resultPanel.classList.remove("is-good", "is-bad");
    resultPanel.classList.add(isGood ? "is-good" : "is-bad");

    resultEmpty.hidden = true;
    resultErrorBox.hidden = true;
    resultContent.hidden = false;

    resultVerdict.textContent = data.prediction;

    const confidencePct = Math.round(data.confidence * 100);
    gaugeValue.textContent = `${confidencePct}%`;

    // Fill the gauge proportionally to the confidence score. Requesting
    // the browser's next animation frame lets the dashoffset transition
    // (defined in CSS) actually animate from its reset value.
    requestAnimationFrame(() => {
      const offset = GAUGE_LENGTH * (1 - data.confidence);
      gaugeFill.style.strokeDashoffset = String(offset);
    });

    probGood.textContent = `${(data.probability_good * 100).toFixed(2)}%`;
    probBad.textContent = `${(data.probability_bad * 100).toFixed(2)}%`;
    modelUsed.textContent = data.model_used || "—";

    resultNote.textContent = isGood
      ? "The model estimates this applicant is likely to repay as agreed."
      : "The model flags elevated default risk for this applicant.";
  }

  async function handleSubmit(event) {
    event.preventDefault();
    clearFormError();

    const { values, errors } = collectFormData();
    if (errors.length > 0) {
      showFormError(errors[0]);
      return;
    }

    setLoading(true);

    try {
      const response = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(values),
      });

      const data = await response.json();

      if (!response.ok) {
        const message = data.details
          ? data.details.join(" ")
          : data.error || "The server could not score this application.";
        showResultError(message);
        return;
      }

      renderResult(data);
    } catch (err) {
      showResultError("Could not reach the server. Please check your connection and try again.");
    } finally {
      setLoading(false);
    }
  }

  form.addEventListener("submit", handleSubmit);

  resetBtn.addEventListener("click", () => {
    clearFormError();
    resetResultPanel();
  });

  checkHealth();
})();
