# Muse

Projet d'Amaury Le Chaffotec, développeur en intelligence artificielle.

Ce dépôt vient d'être initialisé — le contenu arrive bientôt.

## À propos

- Veille technique IA : Mistral, DeepMind, OpenAI, Anthropic, Meta, Hugging Face
- Expérimentations et projets autour des modèles et des agents IA

---

*Initialisé avec l'aide d'Ultron, mon agent personnel.*

## Reproduction : « Don't Train the Model, Evolve the Harness »

Reproduction à petite échelle de la vidéo Hugging Face
[« Don't Train the Model, Evolve the Harness »](https://youtu.be/yZS9o1nhwBw)
(Joel Niklaus), inspirée du papier
[Meta-Harness](https://arxiv.org/abs/2603.28052) et du
[space de démonstration](https://huggingface.co/spaces/joelniklaus/harness-optimization).
Idée testée : **le modèle reste gelé, seul le harness autour de lui évolue**
(code, prompts, post-traitement, boucle de vérification). Aucun fine-tuning.

Code et résultats bruts : [`harness-repro/`](harness-repro/)
(`harness.py`, `run_experiment.py`, `test_harness.py`, `tasks.json`, `results.json`).

### Protocole

- **Modèle (gelé)** : Qwen2.5-0.5B-Instruct, GGUF Q4_K_M via llama.cpp,
  température 0, `repeat_penalty` 1.1, 240 tokens max par génération.
- **Mini-benchmark maison** (pas Harvey LAB) : 4 tâches *dev* + 6 tâches
  *held-out* en français. Chaque tâche demande un livrable markdown avec
  nom de fichier exact, 4 sections imposées, 2 informations à mentionner,
  40–160 mots, marqueur final `FIN`, aucun placeholder.
  **6 critères vérifiés automatiquement par tâche** ; une tâche est
  *all-pass* si les 6 passent.
- **Baseline** : prompt naïf, le modèle choisit le nom du fichier,
  sortie brute enregistrée telle quelle.
- **Tentative prompt structuré** (dev uniquement) : gabarit + checklist.
- **Harness « évolué »** : prompt baseline (le prompt structuré n'a pas aidé
  ce petit modèle) + post-traitement déterministe (nom/emplacement exact du
  livrable forcés par le harness, canonicalisation des titres proches,
  suppression des placeholders, budget de mots appliqué, marqueur final
  garanti — sans inventer de faits ni de sections) + *review gate* :
  contrôle des critères, puis un retry ciblé nommant ce qui manque,
  en gardant le meilleur brouillon.
- **Sélection** : le harness évolué n'est conservé que s'il bat la baseline
  sur le set dev ; l'évaluation finale se fait sur les tâches held-out,
  jamais utilisées pour choisir la variante.
- **Tests** : 9 tests unitaires pytest du harness (modèle factice), tous verts.

### Résultats (run réel, 28 décembre 2026)

| Set | Harness | Critères réussis | All-pass | Appels modèle |
|---|---|---|---|---|
| Dev (4 tâches) | Baseline | 13/24 (54,2 %) | 0/4 | 4 |
| Dev (4 tâches) | Prompt structuré | 13/24 (54,2 %) | 0/4 | 4 |
| Dev (4 tâches) | **Évolué** | **19/24 (79,2 %)** | 0/4 | 8 |
| Held-out (6 tâches) | Baseline | 16/36 (44,4 %) | 0/6 | 6 |
| Held-out (6 tâches) | **Évolué** | **27/36 (75,0 %)** | 0/6 | 12 |

Détail held-out par critère (baseline → évolué, sur 6 tâches) :
nom de fichier exact 3 → 6, sections complètes 0 → 2,
informations présentes 1 → 1, longueur dans les limites 5 → 6,
marqueur final 1 → 6, sans placeholder 6 → 6.

### Ce qui a compté

- **Le post-traitement déterministe**, comme dans la vidéo : forcer le nom
  exact du livrable et le format (marqueur final, longueur, placeholders,
  titres canonicalisés) a apporté l'essentiel du gain
  (+30,6 points de critères en held-out), sans toucher au modèle.
- **Le prompt structuré seul n'a rien apporté** sur ce modèle de 0,5 Md
  (54,2 % en dev, comme la baseline) : la checklist est trop lourde pour lui.
- **Le review gate** a été déclenché sur toutes les tâches évoluées
  (2 appels par tâche) mais n'a pas suffi à faire passer le critère
  « informations présentes » : le modèle peine à inclure les deux faits
  demandés, même quand on les lui renomme. C'est ce qui bloque l'all-pass
  à 0 % partout, là où la vidéo passe de 0 % à 5,0 % en held-out
  (critères 63,4 % → 80,1 %) avec un modèle frontier.

### Limites

- Échelle très réduite : 10 tâches maison, juge 100 % automatique
  (critères formels, pas de qualité de contenu), un seul run par variante.
- Petit modèle local (0,5 Md, quantifié Q4) contre un modèle frontier
  dans la vidéo ; benchmark maison contre Harvey LAB.
- Le harness évolué coûte 2× plus d'appels modèle (retry systématique).
- Les chiffres sont ceux du run commité dans
  [`harness-repro/results.json`](harness-repro/results.json) ;
  relancer `run_experiment.py` peut donner des résultats légèrement
  différents selon la machine.

### Reproduire

```bash
cd harness-repro
pip install llama-cpp-python pytest   # ou wheel CPU précompilée
mkdir -p models
curl -L -o models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf
python -m pytest -q test_harness.py
python run_experiment.py
```
