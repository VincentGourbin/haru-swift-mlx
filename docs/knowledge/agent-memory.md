# Mémoire d'agent

## Conventions de Vincent (reprises de YuE2 / Sperid)
- Documents en français (plan, fiches, base de connaissances) ; code, commentaires et documentation
  utilisateur (`README.md`, `docs/*.md`) en anglais.
- Un fichier `plan/` par section, `PLAN.md` = sommaire ; fiches `tasks/T-x.y.md` à porte chiffrée ;
  ⛔ GATE = Vincent teste lui-même avant la suite.
- Copier depuis les dépôts frères (`reference/`), jamais de dépendance lourde ; mlx-swift dans la
  plage validée `0.31.6..<0.33.0`.
- Aucun chiffre sans profiler et protocole ; un levier < 5 % est retiré avec sa mesure.
- Dépôt GitHub **public** depuis le 2026-11-17 : aucun chemin local, poids, extrait de voix ni audio
  généré dans le dépôt. Pas d'upload HF ni de release sans accord explicite.
- Décisions G-0 : bf16 par défaut, voix de test locale via `HARU_TEST_VOICE`, app autonome (D8-D11).

## État (2026-12-04)
- Jalons 0 à 4 validés (2026-11-17) ; GATE G-4 posée (Vincent converse dans Haru Studio). Depuis : tours, rejeu forcé, annulation d'écho, souffleur (`Prompter`), app (profils, voix Voxtral / enregistrée / synthétique, moniteur système).
- Suite : décomposer les 117 ms de latence sur vrai matériel, Jalon 5 (compile par couche, profils, endurance 60 min), fixtures tiny pour la CI.
- `main` protégée depuis le 2026-12-04 : plus de push direct ; branche + PR, merge squashé seul autorisé. Doc utilisateur : `README.md`, `docs/{CLI,API,Studio,Benchmarks,Weights}.md`, `CHANGELOG.md` (section Unreleased, aucune version publiée).

## Pièges durables
- Haru = une position par trame : régime matrice-vecteur borné par la bande passante, GPU inactif
  ~70 % du temps → mesurer à cadence vivante, juger au p99.
- Référence = haru_mlx (MLX Python), pas PyTorch : parité attendue à l'ulp en fp32 sur la même machine.
