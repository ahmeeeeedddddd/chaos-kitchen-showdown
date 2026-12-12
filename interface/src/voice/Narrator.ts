import type { AgentId, KitchenState } from "@/mock/mockEngine";

// Spoken kitchen narrator backed by the browser's Web Speech Synthesis API.
export class Narrator {
  enabled = true;
  private lastSpokenAt = 0;
  private lastDecisionStep = -100;

  // Speak a short utterance; urgent lines interrupt current speech.
  speak(text: string, urgent = false): void {
    if (!this.enabled || typeof window === "undefined" || !("speechSynthesis" in window)) return;
    const now = Date.now();
    if (!urgent && now - this.lastSpokenAt < 1800) return;
    try {
      if (urgent) window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      utter.rate = 1.08;
      window.speechSynthesis.speak(utter);
      this.lastSpokenAt = now;
    } catch {
      // Ignore synthesis errors in restricted environments.
    }
  }

  // Stop any queued or active speech.
  cancel(): void {
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
  }

  // Narrate notable simulation events and periodic agent decisions.
  narrateStep(state: KitchenState, agent: AgentId): void {
    if (!this.enabled) return;
    const events = state.events ?? [];
    const urgentEvent = events.find((e) =>
      ["burnt", "customer_left", "kitchen_closed", "rush_start", "shift_complete"].includes(e.type),
    );
    if (urgentEvent) {
      this.speak(urgentEvent.text, true);
      return;
    }
    const goodEvent = events.find((e) => e.type === "served");
    if (goodEvent) {
      this.speak(goodEvent.text, false);
      return;
    }
    // Periodically summarize what the agent decided to do.
    if (state.steps - this.lastDecisionStep >= 18) {
      const interesting = ["pick up", "chop", "cook", "plate", "serve"];
      if (interesting.includes(state.action)) {
        this.lastDecisionStep = state.steps;
        const chefText = state.nChefs > 1 ? "Chef one" : agent;
        this.speak(`${chefText} chose to ${state.action}.`, false);
      }
    }
  }

  // Speak a concise status summary in response to the "status" voice command.
  speakStatus(state: KitchenState, agent: AgentId): void {
    const msg = `Episode ${state.episode}. Agent ${agent}. ${state.served} served, ${state.failed} failed, reward ${Math.round(state.reward)}.`;
    this.speak(msg, true);
  }
}
