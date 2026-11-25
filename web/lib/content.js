import data from "../content/stages.json";

export const STAGES = data.stages;
export const AGE_BRACKETS = data.ageBrackets;
export const FUN_FACTS = data.funFacts;
export const SOURCES = data.sources;

export function stageByLabel(label) {
  return STAGES.find((s) => s.label === label) || STAGES[0];
}

export function recommendationsFor(group, ageId) {
  if (ageId === "under18") return data.recommendations.under18;
  return data.recommendations[group] || data.recommendations.moderate;
}

export function ageNote(ageId) {
  return data.ageNotes[ageId] || "";
}

export const UNKNOWN_AGE_BANNER = data.ageNotes.unknownBanner;

// Always prompt a professional for advanced results, under-18s, or atypical loss.
export function needsDoctorPrompt(group, ageId) {
  return group === "advanced" || ageId === "under18";
}
