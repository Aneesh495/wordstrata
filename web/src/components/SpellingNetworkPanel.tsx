import React from "react";
import type { VariantPair } from "../types";

interface Props {
  term: string;
  pairs: VariantPair[];
  onSelectTerm: (t: string) => void;
}

const DEFAULT_SAMPLE_PAIRS: VariantPair[] = [
  { us_form: "color", gb_form: "colour", rule_family: "our_or" },
  { us_form: "center", gb_form: "centre", rule_family: "re_er" },
  { us_form: "organize", gb_form: "organise", rule_family: "ize_ise" },
  { us_form: "analyze", gb_form: "analyse", rule_family: "yze_yse" },
  { us_form: "defense", gb_form: "defence", rule_family: "se_ce" },
  { us_form: "program", gb_form: "programme", rule_family: "gram_gramme" },
  { us_form: "gray", gb_form: "grey", rule_family: "a_e" },
  { us_form: "aluminum", gb_form: "aluminium", rule_family: "um_ium" },
];

export const SpellingNetworkPanel: React.FC<Props> = ({
  term,
  pairs,
  onSelectTerm,
}) => {
  const shown = pairs.length > 0 ? pairs : DEFAULT_SAMPLE_PAIRS;

  return (
    <div className="panel-card">
      <h3>Orthographic Variant Network ({pairs.length > 0 ? `matched for "${term}"` : "curated US/GB examples"})</h3>
      <div className="variant-grid">
        {shown.slice(0, 12).map((p, idx) => (
          <div key={idx} className="variant-edge">
            <button className="chip-btn" onClick={() => onSelectTerm(p.us_form)}>
              US: {p.us_form}
            </button>
            <span className="edge-rule">&harr; {p.rule_family} &harr;</span>
            <button className="chip-btn" onClick={() => onSelectTerm(p.gb_form)}>
              GB: {p.gb_form}
            </button>
          </div>
        ))}
      </div>
    </div>
  );
};
