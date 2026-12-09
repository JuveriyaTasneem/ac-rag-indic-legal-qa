export type Passage = {
  id: number;
  source: string;
  title: string;
  year: number;
  text: string;
};

export type Query = {
  id: string;
  q: string;
  gold: string;
  /** Target length-normalized draft entropy (paper 6.3 examples: 0.24, 1.12). */
  entropy: number;
  /** Tier-0 parametric answer (no retrieval). Deliberately imperfect. */
  param: string;
  /** Sub-queries used by the Tier-3 decomposer. */
  subs: string[];
};

export const PASSAGES: Passage[] = [
  {
    id: 1,
    source: "Constitution of India",
    title: "Article 124 — Establishment of Supreme Court",
    year: 1950,
    text: "There shall be a Supreme Court of India consisting of a Chief Justice of India and, until Parliament by law prescribes a larger number, of not more than seven other Judges. Every Judge of the Supreme Court shall be appointed by the President by warrant under his hand and seal after consultation with such of the Judges of the Supreme Court and of the High Courts as the President may deem necessary. A Judge shall hold office until he attains the age of sixty-five years.",
  },
  {
    id: 2,
    source: "Constitution of India",
    title: "Article 32 — Right to constitutional remedies",
    year: 1950,
    text: "The right to move the Supreme Court by appropriate proceedings for the enforcement of the rights conferred by this Part is guaranteed. The Supreme Court shall have power to issue directions or orders or writs, including writs in the nature of habeas corpus, mandamus, prohibition, quo warranto and certiorari, whichever may be appropriate, for the enforcement of any of the rights conferred by this Part.",
  },
  {
    id: 3,
    source: "Constitution of India",
    title: "Article 226 — Power of High Courts to issue writs",
    year: 1950,
    text: "Notwithstanding anything in article 32, every High Court shall have power, throughout the territories in relation to which it exercises jurisdiction, to issue to any person or authority directions, orders or writs, including writs in the nature of habeas corpus, mandamus, prohibition, quo warranto and certiorari, for the enforcement of any of the rights conferred by Part III and for any other purpose.",
  },
  {
    id: 4,
    source: "Constitution of India",
    title: "Article 21 — Protection of life and personal liberty",
    year: 1950,
    text: "No person shall be deprived of his life or personal liberty except according to procedure established by law. The procedure contemplated by this article must be right, just and fair, and not arbitrary, fanciful or oppressive.",
  },
  {
    id: 5,
    source: "Constitution of India",
    title: "Article 141 — Law declared by Supreme Court to be binding",
    year: 1950,
    text: "The law declared by the Supreme Court shall be binding on all courts within the territory of India. The binding character of a judgment attaches to the ratio decidendi, that is, the principle on which the decision is founded, and not to mere passing observations.",
  },
  {
    id: 6,
    source: "Constitution of India",
    title: "Article 136 — Special leave to appeal",
    year: 1950,
    text: "The Supreme Court may, in its discretion, grant special leave to appeal from any judgment, decree, determination, sentence or order in any cause or matter passed or made by any court or tribunal in the territory of India. Special leave is an extraordinary discretionary remedy and is not granted as a matter of course.",
  },
  {
    id: 7,
    source: "Limitation Act, 1963",
    title: "Section 5 — Extension of prescribed period in certain cases",
    year: 1963,
    text: "Any appeal or any application, other than an application under any of the provisions of Order XXI of the Code of Civil Procedure, 1908, may be admitted after the prescribed period if the appellant or the applicant satisfies the court that he had sufficient cause for not preferring the appeal or making the application within such period. The court must record its satisfaction on sufficient cause, and mere lapse of time without more is not sufficient cause.",
  },
  {
    id: 8,
    source: "Limitation Act, 1963",
    title: "Section 3 — Bar of suits after prescribed period",
    year: 1963,
    text: "Subject to the provisions contained in sections 4 to 24, every suit instituted, appeal preferred and application made after the prescribed period shall be dismissed, although limitation has not been set up as a defence.",
  },
  {
    id: 9,
    source: "Code of Criminal Procedure, 1973",
    title: "Section 389 — Suspension of sentence pending appeal",
    year: 1973,
    text: "Pending any appeal by a convicted person, the Appellate Court may, for reasons to be recorded by it in writing, order that the execution of the sentence or order appealed against be suspended and, if he is in confinement, that he be released on bail, or on his own bond. The power is discretionary and is exercised only when the appeal raises a substantial question and the convict will not abscond.",
  },
  {
    id: 10,
    source: "Indian Penal Code, 1860",
    title: "Section 300 — Murder",
    year: 1860,
    text: "Culpable homicide is murder if the act by which the death is caused is done with the intention of causing death, or with the intention of causing such bodily injury as the offender knows to be likely to cause the death of the person to whom the harm is caused, or if the injury intended is sufficient in the ordinary course of nature to cause death.",
  },
  {
    id: 11,
    source: "Indian Penal Code, 1860",
    title: "Section 304 — Punishment for culpable homicide not amounting to murder",
    year: 1860,
    text: "Whoever commits culpable homicide not amounting to murder shall be punished with imprisonment for life, or imprisonment of either description for a term which may extend to ten years and shall also be liable to fine, if the act is done with the intention of causing death. If the act is done with the knowledge that it is likely to cause death but without any intention to cause death, the punishment may extend to ten years.",
  },
  {
    id: 12,
    source: "Constitution of India",
    title: "Article 14 — Equality before law",
    year: 1950,
    text: "The State shall not deny to any person equality before the law or the equal protection of the laws within the territory of India. Reasonable classification is permitted where it rests on an intelligible differentia with a rational nexus to the object of the law.",
  },
  {
    id: 13,
    source: "Constitution of India",
    title: "Article 39A — Equal justice and free legal aid",
    year: 1976,
    text: "The State shall secure that the operation of the legal system promotes justice, on a basis of equal opportunity, and shall, in particular, provide free legal aid, by suitable legislation or schemes, to ensure that opportunities for securing justice are not denied to any citizen by reason of economic or other disabilities.",
  },
  {
    id: 14,
    source: "Code of Criminal Procedure, 1973",
    title: "Section 125 — Order for maintenance of wives, children and parents",
    year: 1973,
    text: "If any person having sufficient means neglects or refuses to maintain his wife, unable to maintain herself, or his legitimate or illegitimate minor child, or his father or mother unable to maintain himself or herself, a Magistrate of the first class may order such person to make a monthly allowance for the maintenance of such person.",
  },
];

export const QUERIES: Query[] = [
  {
    id: "q1",
    q: "Which article of the Constitution governs the establishment of the Supreme Court?",
    gold:
      "Article 124 establishes the Supreme Court of India. It consists of the Chief Justice of India and other Judges appointed by the President, and a Judge holds office until the age of sixty-five years.",
    entropy: 0.24,
    param:
      "Article 124 establishes the Supreme Court of India. The Court consists of the Chief Justice of India and other Judges appointed by the President, who hold office until the age of sixty-five years.",
    subs: [],
  },
  {
    id: "q2",
    q: "How does writ jurisdiction under Article 32 differ from Article 226?",
    gold:
      "Article 32 guarantees the right to move the Supreme Court for enforcement of fundamental rights under Part III, and the Supreme Court may issue writs for that purpose. Article 226 gives every High Court power to issue writs for the enforcement of Part III rights and also for any other purpose, so its reach is wider than Article 32.",
    entropy: 0.47,
    param:
      "Article 32 gives the Supreme Court power to issue writs for the enforcement of fundamental rights. Article 226 gives High Courts a similar power, but only for the enforcement of fundamental rights.",
    subs: ["writ jurisdiction Article 32 Supreme Court", "writ jurisdiction Article 226 High Court other purpose"],
  },
  {
    id: "q3",
    q: "Can a criminal appeal filed after the limitation period be admitted, and can the sentence be suspended while that appeal is pending?",
    gold:
      "An appeal filed after the prescribed period may be admitted under section 5 of the Limitation Act, 1963 if the appellant satisfies the court that there was sufficient cause for the delay, and the court must record that satisfaction. Once the appeal is admitted, the appellate court may suspend the execution of the sentence under section 389 of the Code of Criminal Procedure, 1973 for reasons recorded in writing and release the convict on bail.",
    entropy: 0.97,
    param:
      "An appeal filed after the limitation period can be admitted if the court is satisfied that there was sufficient cause for the delay. The appellate court may also suspend the sentence and release the convict on bail.",
    subs: [
      "condonation of delay sufficient cause appeal Limitation Act section 5",
      "suspension of sentence pending appeal section 389 CrPC",
    ],
  },
  {
    id: "q4",
    q: "What procedure is required before a person is deprived of life or personal liberty under Article 21?",
    gold:
      "Article 21 provides that no person shall be deprived of life or personal liberty except according to procedure established by law. The procedure must be right, just and fair, and not arbitrary, fanciful or oppressive.",
    entropy: 0.29,
    param:
      "Article 21 says that no person shall be deprived of life or personal liberty except according to procedure established by law, and the procedure must be fair and just.",
    subs: [],
  },
  {
    id: "q5",
    q: "When does culpable homicide amount to murder, and what is the punishment if it does not?",
    gold:
      "Culpable homicide is murder under section 300 of the Indian Penal Code when the act is done with the intention of causing death, or with the intention of causing bodily injury known to be likely to cause death, or where the injury intended is sufficient in the ordinary course of nature to cause death. If the offence does not fall within section 300, section 304 punishes culpable homicide not amounting to murder with imprisonment for life or up to ten years and fine.",
    entropy: 0.71,
    param:
      "Culpable homicide is murder when the act is done with the intention of causing death. If it is not murder, section 304 punishes the offender with imprisonment which may extend to ten years.",
    subs: ["culpable homicide is murder section 300 intention", "punishment culpable homicide not amounting to murder section 304"],
  },
  {
    id: "q6",
    q: "Are judgments of the Supreme Court binding on all courts in India?",
    gold:
      "Article 141 provides that the law declared by the Supreme Court is binding on all courts within the territory of India. The binding effect attaches to the ratio decidendi, the principle on which the decision is founded, and not to mere passing observations.",
    entropy: 0.31,
    param:
      "Judgments of the Supreme Court are binding on all courts in India under Article 141, and the binding part is the principle on which the decision rests.",
    subs: [],
  },
];

export const TABLE3 = [
  { name: "Zero-Shot (Llama-3.1-8B)", f1: 0.441, rouge: 0.398, mlF1: 0.362, faith: 51.4, lat: 0.85 },
  { name: "Static Hybrid RAG, k=5 (Mistral-7B)", f1: 0.671, rouge: 0.629, mlF1: 0.604, faith: 81.0, lat: 2.58 },
  { name: "Static Hybrid RAG, k=5 (Llama-3.1-8B)", f1: 0.689, rouge: 0.645, mlF1: 0.621, faith: 82.3, lat: 2.72 },
  { name: "FLARE (Llama-3.1-8B)", f1: 0.715, rouge: 0.668, mlF1: 0.64, faith: 84.1, lat: 3.45 },
  { name: "AC-RAG (ours, Llama-3.1-8B)", f1: 0.742, rouge: 0.694, mlF1: 0.673, faith: 86.4, lat: 1.79 },
];

export const TABLE4 = [
  { name: "Full AC-RAG (τ_high 0.35, τ_low 0.85)", f1: 0.742, faith: 86.4, k: 3.1, lat: 1.79 },
  { name: "Dense-only BGE-M3 (no sparse weight)", f1: 0.706, faith: 83.1, k: 3.1, lat: 1.74 },
  { name: "Always retrieve (τ_high = 0.0)", f1: 0.744, faith: 86.7, k: 4.6, lat: 2.38 },
  { name: "Cap at k=3 (no Tier 3 expansion)", f1: 0.709, faith: 83.5, k: 2.1, lat: 1.46 },
  { name: "Random routing (avg k = 3.1)", f1: 0.662, faith: 78.9, k: 3.1, lat: 1.81 },
];

/** Latency model from the paper's measured runs (seconds). */
export const LATENCY_MODEL = { probe: 0.18, k0: 0.44, k3: 1.44, k8: 2.17 };
