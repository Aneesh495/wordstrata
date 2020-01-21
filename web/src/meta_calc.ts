export interface ForestItem {
  label: string;
  estimate: number;
  standardError: number;
}

export interface PooledMetaSummary {
  pooledEstimate: number;
  pooledSe: number;
  ciLow: number;
  ciHigh: number;
  tau2: number;
  iSquaredPct: number;
  cochranQ: number;
}

/**
 * DerSimonian-Laird random-effects meta-analysis pooler for cross-corpus or cohort estimates.
 */
export function computeRandomEffectsPool(items: ForestItem[]): PooledMetaSummary | null {
  const valid = items.filter(
    (it) => Number.isFinite(it.estimate) && Number.isFinite(it.standardError) && it.standardError > 0,
  );
  const k = valid.length;
  if (k === 0) return null;
  if (k === 1) {
    const e = valid[0].estimate;
    const se = valid[0].standardError;
    return {
      pooledEstimate: e,
      pooledSe: se,
      ciLow: e - 1.96 * se,
      ciHigh: e + 1.96 * se,
      tau2: 0,
      iSquaredPct: 0,
      cochranQ: 0,
    };
  }

  const wFe = valid.map((it) => 1 / (it.standardError * it.standardError));
  const sumW = wFe.reduce((a, b) => a + b, 0);
  const muFe = valid.reduce((acc, it, idx) => acc + wFe[idx] * it.estimate, 0) / sumW;

  const qStat = valid.reduce((acc, it, idx) => acc + wFe[idx] * (it.estimate - muFe) ** 2, 0);
  const df = k - 1;
  const i2 = qStat > df ? ((qStat - df) / Math.max(qStat, 1e-12)) * 100 : 0;
  const cDen = sumW - wFe.reduce((acc, w) => acc + w * w, 0) / sumW;
  const tau2 = Math.max(0, (qStat - df) / Math.max(cDen, 1e-12));

  const wRe = valid.map((it) => 1 / (it.standardError * it.standardError + tau2));
  const sumWre = wRe.reduce((a, b) => a + b, 0);
  const muRe = valid.reduce((acc, it, idx) => acc + wRe[idx] * it.estimate, 0) / sumWre;
  const seRe = Math.sqrt(1 / sumWre);

  return {
    pooledEstimate: Number(muRe.toFixed(5)),
    pooledSe: Number(seRe.toFixed(5)),
    ciLow: Number((muRe - 1.95996 * seRe).toFixed(5)),
    ciHigh: Number((muRe + 1.95996 * seRe).toFixed(5)),
    tau2: Number(tau2.toFixed(6)),
    iSquaredPct: Number(i2.toFixed(2)),
    cochranQ: Number(qStat.toFixed(4)),
  };
}
