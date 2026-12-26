# SmartSales RL Agent

### Intelligent B2B Sales Decision Support · Deep Reinforcement Learning × Salesforce Agentforce

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Salesforce](https://img.shields.io/badge/Salesforce-00A1E0?logo=salesforce&logoColor=white)
![Version](https://img.shields.io/badge/PPO-4.0%20contextual-334155)
![Agentforce](https://img.shields.io/badge/Agentforce-GenAI-7654B3)

SmartSales est un système hybride d'aide à la décision commerciale B2B SaaS. Il recommande la **Next Best Action** à partir du contexte du prospect, de ses interactions et du temps restant dans son cycle de vente. Contrairement à un assistant qui s'appuie uniquement sur un LLM, SmartSales sépare l'optimisation séquentielle de la décision, l'assistance générative et la validation humaine.

Le projet couvre l'ensemble de la chaîne : génération de données synthétiques, environnement de simulation, comparaison de quatre algorithmes de Deep Reinforcement Learning, optimisation et export d'un modèle PPO contextualisé, API FastAPI, intégration Salesforce, dashboard et assistant conversationnel Agentforce.

> **Statut : prototype académique V4 fonctionnel.** L'intégration a été testée dans une organisation Salesforce Developer Edition. Les prospects, les réactions, les conversions et les gains de performance sont issus de simulations, non de ventes réelles. Aucun email, appel ou changement de statut commercial n'est exécuté automatiquement.

### Résultats clés

| Indicateur | Résultat |
|---|---:|
| Prospects synthétiques générés | 22 000 |
| Prospects intégrés dans Salesforce | 1 500 |
| Conversion PPO optimisé — validation indépendante (1 000 épisodes) | **52,70 %** vs 43,90 % Rule-based |
| Conversion PPO optimisé — cohorte Salesforce (1 500 prospects) | **41,93 %** vs 36,40 % Rule-based |
| Conversions simulées supplémentaires sur la cohorte Salesforce | **+83** (+5,53 points) |
| Tests Python | 185 réussis |
| Tests Apex lors du dernier déploiement vérifié | 15/15 réussis |
| Agentforce | Lecture des KPI et comparaison PPO / Rule-based vérifiées en Preview |

### Navigation

- [Objectifs](#1-objectifs) · [Architecture](#2-architecture-globale) · [Organisation du projet](#3-organisation-du-projet)
- [Modélisation MDP](#4-modélisation-du-problème-mdp) · [State Builder](#5-state-builder--du-crm-aux-six-variables) · [Algorithmes DRL](#6-algorithmes-de-deep-reinforcement-learning)
- [Résultats de validation](#7-résultats-dentraînement-et-validation) · [Cohortes CRM](#8-bases-crm-simulées-et-validation-à-grande-échelle) · [Salesforce](#9-intégration-salesforce--1-500-prospects)
- [SmartSales AI Copilot et Agentforce](#95-smartsales-ai-copilot-et-agentforce) · [Démarrage](#10-démarrage-du-projet-sous-windows) · [Déploiement Salesforce](#11-démarrage-de-lintégration-salesforce)
- [Reproductibilité](#12-reproductibilité-des-expériences) · [Technologies](#13-technologies-utilisées) · [Limites et perspectives](#14-état-du-projet-et-limites)

### Quatre responsabilités, une seule politique décisionnelle

| Composant | Responsabilité | Ne doit pas faire |
|---|---|---|
| PPO | Choisir une action et produire les probabilités de politique | Générer du contenu commercial |
| Agentforce / LLM | Analyser le contexte, assister et préparer l'action recommandée | Remplacer PPO, modifier ses probabilités ou exécuter une action |
| Salesforce | Centraliser les données et afficher les recommandations, KPI et brouillons | Confondre résultats simulés et activités réelles |
| Commercial | Vérifier le contenu et approuver ou refuser | Déléguer automatiquement la décision finale au LLM |

La voie principale utilise **Salesforce Einstein / Prompt Builder et Agentforce**. Ollama ou un fournisseur HTTPS configuré restent des options de secours, désactivées par défaut. Le parcours natif n'exige ni Ollama, ni clé API externe, ni exposition de localhost. Voir le [guide Salesforce natif](deployment/SALESFORCE_NATIVE_COPILOT.md) et le [guide du Copilot Python facultatif](deployment/COPILOT.md).


## 1. Objectifs

- Personnaliser la stratégie commerciale selon le profil et l'évolution de chaque prospect.
- Maximiser les conversions tout en limitant les coûts, la fatigue et les disqualifications injustifiées.
- Comparer DQN, DDQN, VPG et PPO dans un environnement de vente commun.
- Exploiter les données d'un CRM grâce à un State Builder.
- Présenter les recommandations, les probabilités des actions et les résultats agrégés dans Salesforce, avec validation humaine.

## 2. Architecture globale

```mermaid
flowchart TD
    S["Génération de prospects synthétiques"] --> DS["Cohortes CRM"]
    DS --> ENV["Environnement V4 : transitions et récompenses"]
    ENV <--> TRAIN["Entraînement DRL : DQN, DDQN, VPG, PPO"]
    TRAIN --> MODEL["PPO V4 exporté"]
    DS --> SF["Salesforce CRM - Lead"]
    SF --> CLI["Connecteur Python / Salesforce CLI"]
    CLI --> API["FastAPI / v4"]
    API --> SB["State Builder : 12 champs vers 6 variables"]
    SB --> MODEL
    MODEL --> GATE["Action, probabilités, safety guardrails"]
    GATE --> PUB["Publication explicite du snapshot"]
    PUB --> LWC["Lightning - recommandation"]
    PUB --> APEX["Apex - contexte vérifié, lecture seule"]
    CLI --> SIM["Simulation des cycles de vente"]
    MODEL --> SIM
    SIM --> DASH["Dashboard - KPI et comparaison"]
    PUB --> DASH
    DASH --> APEX
    APEX --> GEN["Einstein / Prompt Builder et Agentforce"]
    GEN --> HUMAN["Commercial - validation finale"]
    LWC --> HUMAN
    HUMAN --> REV["Approbation ou refus dans LWC"]
```

La boucle d'interaction avec l'environnement est utilisée pour l'entraînement et l'évaluation. Dans Salesforce, le modèle exporté réalise l'inférence sans réentraînement automatique.

## 3. Organisation du projet

```text
SmartSales-RL-Agent/
├── experiments/
│   ├── optimization/       # Environnement V4, entraînement et comparaison
│   ├── common/             # Composants partagés
│   ├── legacy/             # Expériences archivées
│   └── v1 ... v3_3/        # Versions historiques (reproductibilité)
├── crm_simulation/
│   ├── outputs/            # 5 500 prospects initiaux
│   ├── outputs_diverse_v2/ # 5 500 prospects diversifiés
│   ├── outputs_diverse_v3/ # 11 000 prospects diversifiés
│   ├── results/            # Résultats consolidés
│   ├── generate_diverse.py
│   └── evaluate_cohorts.py
├── deployment/
│   ├── api/                # API FastAPI et State Builder
│   ├── models/             # Modèles PyTorch et métadonnées
│   ├── validation/         # Validation des modèles exportés
│   └── salesforce/         # Connecteur, données, Apex, LWC et manifests
├── tests/                  # Tests automatisés
├── docs/archive/           # Documentation historique
├── requirements.txt
└── README.md
```

L'environnement de référence est [sales_env_contextual.py](experiments/optimization/sales_env_contextual.py). Les anciennes versions sont conservées à des fins de traçabilité ; elles ne constituent pas des environnements supplémentaires nécessaires au fonctionnement de V4.

## 4. Modélisation du problème (MDP)

Le problème est défini comme un processus de décision markovien : **MDP = (S, A, P, R, γ)**.

- **S** : état observable du prospect.
- **A** : espace de cinq actions commerciales.
- **P** : dynamique stochastique de transition et réactions du prospect.
- **R** : récompense associée aux conséquences d'une action.
- **γ** : facteur d'actualisation des récompenses futures.

### 4.1 État du prospect

| Variable | Signification | Domaine |
|---|---|---|
| engagement | Niveau d'interaction avec l'entreprise | [0, 1] |
| interest | Intérêt pour le produit | [0, 1] |
| budget | Capacité d'achat relative au prix | [0, 1] |
| readiness | Préparation à l'achat | [0, 1] |
| fatigue | Pression commerciale et saturation | [0, 1] |
| remaining_time | Temps restant dans le cycle de vente | [0, 1] |

Un état est constitué de six valeurs numériques. Un budget normalisé égal à 1 signifie que le prospect dispose d'un budget au moins égal au prix du produit.

### 4.2 Actions

| ID | Action | Effet attendu | Coût simulé |
|---:|---|---|---:|
| 0 | Email | Nurturing et entretien de l'intérêt | 0,25 |
| 1 | Call | Échange direct et qualification | 0,80 |
| 2 | Demo | Présentation du produit et progression vers l'achat | 1,60 |
| 3 | Wait | Laisser le prospect récupérer, au prix du temps consommé | 0,15 |
| 4 | Disqualify | Clôturer un prospect non pertinent | 0 |

Aucune action n'est forcée par un quota de fréquence. Une action peut être rarement recommandée si elle est peu pertinente, mais les cinq actions sont disponibles dans V4 et utilisées par le modèle PPO retenu.

### 4.3 Simulation des réactions

Après une action de contact, l'environnement échantillonne une réaction positive, neutre ou négative en fonction du contexte du prospect. L'intérêt, l'engagement, la readiness, la fatigue et le temps peuvent évoluer. L'attente permet la récupération de la fatigue ; le budget reste fixe durant un épisode.

Le cycle comporte au maximum 20 décisions. Il se termine par une conversion, un abandon (churn), une expiration (timeout) ou une disqualification justifiée/injustifiée. La conversion nécessite notamment une capacité d'achat suffisante et une opportunité de conclusion lors d'un appel ou d'une démonstration avec réaction positive.

### 4.4 Récompenses

| Événement | Récompense de base |
|---|---:|
| Conversion | +40 |
| Churn | −25 |
| Timeout | −15 |
| Disqualification injustifiée | −35 |
| Action | Déduction du coût de l'action |

L'entraînement ajoute un reward shaping potentiel pour faciliter l'apprentissage. Il est désactivé dans les évaluations de référence afin de mesurer les résultats commerciaux simulés sur une base commune. Les coûts et récompenses sont des unités de simulation, pas des montants financiers réels.

## 5. State Builder : du CRM aux six variables

Le State Builder transforme les **12 champs d'entrée CRM** (dont l'identifiant du prospect) en **6 caractéristiques normalisées**, directement compatibles avec les entrées du réseau.

| Champ CRM (API) | Champ Salesforce | Usage |
|---|---|---|
| lead_id | Id | Identification |
| emails_opened | Emails_Opened__c | Engagement |
| emails_replied | Emails_Replied__c | Engagement |
| calls_answered | Calls_Answered__c | Engagement |
| interest_score | Interest_Score__c | Intérêt |
| available_budget | Available_Budget__c | Budget |
| product_price | Product_Price__c | Budget |
| readiness_score | Readiness_Score__c | Readiness |
| contacts_last_7_days | Contacts_Last_7_Days__c | Fatigue |
| days_since_last_contact | Days_Since_Last_Contact__c | Fatigue |
| days_remaining | Days_Remaining__c | Temps restant |
| sales_cycle_days | Sales_Cycle_Days__c | Temps restant |

En notant `clip(x) = min(1, max(0, x))` :

```text
engagement = 0.30 × clip(emails_opened / 5)
           + 0.40 × clip(emails_replied / 3)
           + 0.30 × clip(calls_answered / 3)

interest       = clip(interest_score / 100)
budget         = clip(available_budget / product_price)
readiness      = clip(readiness_score / 100)
fatigue        = clip(contacts_last_7_days / 7)
                 × (1 - clip(days_since_last_contact / 7))
remaining_time = clip(days_remaining / sales_cycle_days)
```

Les scores, compteurs, montants et durées sont contrôlés ; le prix et la durée totale du cycle doivent être strictement positifs.

## 6. Algorithmes de Deep Reinforcement Learning

| Algorithme | Principe |
|---|---|
| DQN | Apprend Q(s,a) avec un réseau de valeurs et sélectionne l'action de valeur maximale. |
| DDQN | Sépare le choix de l'action (réseau online) de son évaluation (réseau target), pour limiter le biais de surestimation. |
| VPG | Met à jour directement la politique par gradient de politique, selon les retours/avantages. |
| PPO-Clip | Optimise une politique actor-critic tout en limitant l'amplitude des mises à jour avec un objectif clippé. |

### 6.1 Modèle retenu : PPO contextual V4

Le modèle acteur-critique comporte deux couches cachées de 64 neurones avec activation Tanh. L'acteur calcule une distribution de probabilité sur les cinq actions ; le critique estime V(s), c'est-à-dire le retour actualisé attendu dans le simulateur.

PPO utilise un ratio entre la probabilité de l'action sous la nouvelle et l'ancienne politique, ainsi qu'un avantage estimé par GAE. Le clipping à 0,2 limite les mises à jour trop importantes.

| Paramètre | Valeur du modèle exporté |
|---|---|
| Algorithme | PPO-Clip |
| Version | 4.0-contextual |
| Framework | PyTorch |
| Initialisation | Behavior cloning sur une politique de règles, puis optimisation PPO seule |
| Graine sélectionnée | 73 |
| Étapes PPO du modèle exporté | 100 000 |
| Learning rate | 0,00012 |
| Gamma / GAE lambda | 0,99 / 0,95 |
| Clip / coefficient d'entropie | 0,2 / 0,008 |
| Inférence | Greedy (argmax des probabilités) |
| Modèle | [ppo_contextual_v4.pth](deployment/models/ppo_contextual_v4.pth) |

L'initialisation est effectuée sur 6 000 états étiquetés pendant 18 epochs, puis l'agent apprend dans l'environnement. Plusieurs configurations et graines ont été évaluées. La sélection tient compte des performances, de la diversité des actions et des contrôles de sécurité. Les métadonnées et l'empreinte SHA-256 du modèle sont disponibles dans [contextual_model_metadata.json](deployment/models/contextual_model_metadata.json).

**Important :** la probabilité d'une action est une probabilité de politique, et non une probabilité que le prospect convertisse. V(s) n'est ni un montant ni un taux de conversion.

## 7. Résultats d'entraînement et validation

Sur les cinq graines approfondies du PPO contextualisé, le taux de conversion moyen est de **55,36 % ± 1,35 point** contre 45,80 % pour la stratégie de règles, dans la distribution synthétique de cette expérience.

### Évaluation indépendante du modèle retenu — 1 000 épisodes

| Indicateur | PPO V4 | Rule-based |
|---|---:|---:|
| Conversion | **52,70 %** | 43,90 % |
| Churn | **0,10 %** | 3,00 % |
| Timeout | 23,40 % | 27,10 % |
| Disqualification justifiée | 23,80 % | 26,00 % |
| Disqualification injustifiée | 0,00 % | 0,00 % |
| Récompense moyenne | **12,73** | 7,03 |
| Coût moyen | **4,81** | 5,71 |

Répartition des actions PPO : Email 679, Call 1 591, Demo 1 873, Wait 2 490 et Disqualify 238, soit **6 871 décisions**. Les cinq actions sont représentées.

## 8. Bases CRM simulées et validation à grande échelle

Trois cohortes contiennent des profils diversifiés et des cas limites : prospects prêts à acheter, silencieux, fortement intéressés, surcontactés, budgets insuffisants ou proches du prix, cycles urgents ou expirés et signaux contradictoires.

| Cohorte | Standards | Cas spéciaux | Total | Actifs | Expirés |
|---|---:|---:|---:|---:|---:|
| Originale | 5 000 | 500 | 5 500 | 5 414 | 86 |
| Diversifiée V2 | 5 000 | 500 | 5 500 | 5 450 | 50 |
| Diversifiée V3 | 10 000 | 1 000 | 11 000 | 10 900 | 100 |
| **Total** | **20 000** | **2 000** | **22 000** | **21 764** | **236** |

Ces cohortes comprennent également 113 937 historiques d'activités illustratifs. Les cycles actifs sont évalués par deux politiques, soit **43 528 épisodes** sur les mêmes profils et graines, sans réentraîner les politiques.

### Conversion simulée par cohorte (prospects actifs)

| Cohorte | PPO V4 | Rule-based | PPO parmi les budgets suffisants |
|---|---:|---:|---:|
| Originale (5 500) | **13,34 %** | 11,54 % | 54,00 % |
| Diversifiée V2 (5 500) | **40,39 %** | 34,83 % | 61,22 % |
| Diversifiée V3 (11 000) | **40,10 %** | 34,70 % | 59,84 % |
| Ensemble | **33,51 %** | 28,97 % | 59,61 % |

La base initiale contient environ 75,3 % de budgets insuffisants, contre 32,98 % dans V3. Cette différence explique en partie les taux de conversion plus faibles et les disqualifications de la première cohorte.

Sur l'ensemble des cohortes, le PPO présente 0,04 % de churn contre 1,84 % pour la stratégie de règles, et 29,94 % de timeout contre 25,42 %. Les deux politiques ont 0 % de disqualification injustifiée selon les critères du simulateur.

Résultats détaillés : [résumé par cohorte](crm_simulation/results/episode_summary.csv), [résultats par scénario](crm_simulation/results/episode_by_scenario.csv), [premières actions](crm_simulation/results/first_action_comparison.csv), [rapport JSON](crm_simulation/results/episode_report.json).

## 9. Intégration Salesforce : 1 500 prospects

L'intégration utilise Salesforce Developer Edition, la Salesforce CLI, des champs Lead personnalisés, un identifiant externe de simulation et des composants Lightning Web Components (LWC). Pour respecter la capacité de stockage de l'organisation, 1 500 prospects ont été importés : 500 issus de V3 et 1 000 issus de V2.

Les identités de démonstration utilisent des noms fictifs, des entreprises, fonctions et villes plausibles, ainsi que des coordonnées non routables (domaines .invalid).

### 9.1 Inférence sur les données Salesforce

Le connecteur a lu 1 500 Lead et reçu 1 500 prédictions V4, sans entrée CRM invalide.

| Action | Recommandation PPO brute | En attente d'approbation humaine |
|---|---:|---:|
| Email | 342 | 338 |
| Call | 179 | 179 |
| Demo | 330 | 289 |
| Wait | 326 | 306 |
| Disqualify | 323 | 323 |
| **Total** | **1 500** | **1 435** |

Les 65 dossiers restants nécessitent une revue spécifique (20 prospects prêts à acheter et 45 cycles expirés). L'inférence initiale n'a modifié aucun enregistrement Salesforce ; la publication des recommandations est une opération distincte.

### 9.2 Simulation complète des réactions et conversions

Le simulateur reproduit chaque cycle en faisant évoluer le prospect après chaque action. Une même population Salesforce de 1 500 prospects est simulée pour PPO et Rule-based, dont 45 cycles initialement expirés (aucune action).

| Résultat | PPO V4 | Rule-based |
|---|---:|---:|
| Conversion | **629** | 546 |
| Churn | **1** | 29 |
| Timeout | 473 | 435 |
| Disqualification justifiée | 352 | 445 |
| Disqualification injustifiée | 0 | 0 |
| Expiré avant simulation | 45 | 45 |
| **Conversion / 1 500** | **41,93 %** | **36,40 %** |
| Conversion / 1 455 actifs | **43,23 %** | 37,53 % |

Le PPO obtient **83 conversions simulées supplémentaires, soit +5,53 points de pourcentage** sur les 1 500 prospects.

#### Actions au cours des cycles

| Action | Nombre d'actions PPO | Prospects distincts PPO | Nombre d'actions Rule-based |
|---|---:|---:|---:|
| Email | 735 | 390 | 486 |
| Call | 1 354 | 647 | 1 270 |
| Demo | 2 469 | 927 | 2 781 |
| Wait | 2 730 | 898 | 2 074 |
| Disqualify | 352 | 352 | 445 |
| **Total** | **7 640** | — | **7 056** |

Un prospect peut recevoir plusieurs actions, y compris plusieurs actions du même type. Les nombres de prospects distincts ne doivent donc pas être additionnés.

| Réactions simulées | PPO V4 | Rule-based |
|---|---:|---:|
| Positive | 2 937 | 2 406 |
| Neutre | 1 196 | 1 353 |
| Négative | 425 | 778 |
| Non applicable (Wait / Disqualify) | 3 082 | 2 519 |

Les conversions et réactions décrivent des résultats de simulation et non des ventes ou des contacts réellement effectués. Source : [résultats Salesforce de démonstration](crm_simulation/results/salesforce_demo_summary.json).

### 9.3 Étude comparative DQN / DDQN / VPG / PPO sur les mêmes 1 500 prospects

Les quatre algorithmes ont été entraînés dans V4 avec un budget commun de 30 000 étapes, sur trois graines (71, 72 et 73), soit 12 entraînements et 18 000 évaluations de prospects.

| Algorithme | Conversion moyenne ± écart-type (points) | Récompense moyenne | Coût moyen |
|---|---:|---:|---:|
| DQN | 0,18 % ± 0,20 | −13,65 | 1,46 |
| DDQN | 0,29 % ± 0,50 | −13,49 | 1,48 |
| VPG | **24,29 % ± 3,51** | −9,96 | 7,59 |
| PPO (30 000 étapes) | 8,36 % ± 14,47 | −12,26 | 2,30 |

**Référence opérationnelle : PPO V4 optimisé (100 000 étapes + warm start) : 41,93 %**, contre 36,40 % pour Rule-based.

VPG est le meilleur des quatre dans le benchmark court à budget identique. Le PPO optimisé est le modèle choisi pour le prototype et obtient un résultat supérieur sur cette population, mais son budget d'entraînement et son initialisation diffèrent. On ne peut pas conclure à une supériorité intrinsèque de PPO sur les autres algorithmes sans une comparaison supplémentaire dans les mêmes conditions.

Le graphique comparatif du dashboard présente les quatre algorithmes en distinguant le budget du PPO optimisé. Le résultat du PPO court reste documenté pour préserver la transparence.

Source : [benchmark V4 à 30 000 étapes](experiments/optimization/results/comparison_v4_30000/comparison.json).

### 9.4 Interface utilisateur et tableau de bord

- **Fiche Lead — SmartSales :** recommandation V4, probabilités des cinq actions, indicateurs de revue, approbation ou refus par un utilisateur.
- **SmartSales — Tableau de bord :** distribution des recommandations et des décisions humaines, résultats des cycles simulés, conversions, réactions et comparaison des algorithmes sur les 1 500 prospects.
- **Sécurité :** accès via permission sets, contrôles de données et de fraîcheur de la recommandation, aucune exécution automatique d'actions commerciales.
- **Séparation des données :** les résultats des cycles sont stockés séparément dans un champ dédié, sans présenter les réactions simulées comme de véritables activités Salesforce.

Le code Apex, les LWC et les manifests sont dans [deployment/salesforce](deployment/salesforce/). Les mises à jour du dashboard doivent être déployées dans l'organisation pour être visibles.

### 9.5 SmartSales AI Copilot et Agentforce

#### Deux modes complémentaires dans Salesforce

1. **Copilot Lightning (LWC)** : sur la fiche Lead, le composant présente la recommandation PPO, l'état normalisé, les probabilités et les flags, puis permet de demander une analyse, un brouillon ou une réponse contextuelle. Le service Apex appelle des templates Flex natifs via `ConnectApi.EinsteinLLM` et valide la structure des réponses.
2. **SmartSales Assistant (Agentforce)** : assistant conversationnel interne configuré dans Agentforce Builder. Le subagent `SmartSales Decision Support` utilise l'action Apex en lecture seule `Read SmartSales PPO Context` (`SmartSalesAgentforceAction.read`) pour interroger le contexte Lead ou les KPI du dashboard.

Ces parcours consultent la dernière recommandation PPO **publiée** dans Salesforce, et non une nouvelle inférence automatique à chaque question. Apex vérifie la fraîcheur du snapshot par rapport aux champs CRM et contrôle les probabilités et les indicateurs de sécurité. En cas de données obsolètes, il faut republier la recommandation à partir de l'API V4.

```mermaid
flowchart LR
    A["Salesforce Lead"] --> B["Connector + FastAPI"]
    B --> C["State Builder (6 features)"]
    C --> D["PPO V4"]
    D --> E["Safety guardrails"]
    E --> F["Verified CRM snapshot"]
    F --> G["Apex read-only context"]
    G --> H["SmartSales Assistant / Agentforce"]
    G --> I["Einstein Prompt Builder / LWC"]
    H --> J["Commercial: review"]
    I --> J
    J --> K["Approve or refuse in LWC"]
```

#### Assistance adaptée à l'action PPO

| Action recommandée | Assistance générative |
|---|---|
| Email | Objet et brouillon professionnel, adaptés aux informations disponibles |
| Call | Script d'appel, questions de qualification, objections potentielles à vérifier |
| Demo | Agenda de démonstration, points à présenter, invitation à préparer |
| Wait | Analyse de la fatigue et du contexte, éléments à surveiller avant le prochain contact |
| Disqualify | Rapport interne, critères CRM et demande de validation humaine ; aucun changement du statut Lead |

Les flags et un refus humain limitent le Copilot à l'analyse interne. Un brouillon ne constitue pas une nouvelle décision PPO. Une explication contextuelle n'est pas une preuve causale du fonctionnement des poids du réseau.

#### Dashboard et intelligence conversationnelle

Le dashboard agrège les recommandations, la fatigue, les dossiers à revoir, les résultats de cycles simulés, les taux de conversion et les benchmarks historiques. Les priorités sont calculées selon des critères explicites : recommandations Demo/Call valides, non bloquées et en attente, cycle actif, budget suffisant, intérêt et readiness d'au moins 70/100, fatigue inférieure à 0,7. Les dix meilleurs dossiers sont triés par la somme intérêt + readiness.

Le LWC natif demande au modèle de sélectionner des identifiants de faits vérifiés ; les valeurs affichées sont ensuite rendues par Apex, sans recalcul de statistiques par le LLM. Agentforce reçoit ces faits via l'action de lecture seule ; ses formulations restent génératives et doivent être contrôlées. La liste nominative des priorités reste dans le dashboard, pas dans les données transmises à l'action Agentforce.

Exemples de questions :

- Compare the performance of PPO and the Rule-Based policy using verified SmartSales simulation results.
- Compare DQN, DDQN, VPG and PPO based on verified SmartSales experimental conversion rates.
- What is the distribution of PPO recommended actions?
- Why are some prospects flagged for human review?
- Explain the published recommendation for Lead [Salesforce Lead ID].
- Help me prepare the recommended action for Lead [Salesforce Lead ID].

La comparaison PPO / Rule-based a été validée en Preview avec les résultats 52,70 % / 43,90 % sur 1 000 épisodes et 629 / 546 conversions sur 1 500 prospects. Les autres questions sont des scénarios de vérification, notamment les tests Lead individuels à compléter. Le benchmark à budget court ne doit jamais être confondu avec le PPO V4 optimisé.

#### Configuration de l'agent

| Élément | Valeur |
|---|---|
| Agent | SmartSales Assistant (interne) |
| Subagent | SmartSales Decision Support |
| Action Apex | Read SmartSales PPO Context |
| Entrées | `scope` = `dashboard` ou `lead` ; `leadId` obligatoire pour le contexte individuel |
| Sorties | `contextJson` et `status` |
| Templates natifs LWC | `SmartSales_Lead_Copilot` et `SmartSales_Dashboard_Copilot` |

Dans Agentforce Builder, placer l'action Apex dans le subagent, pas dans le routeur hyperclassifier. Configurer les instructions à partir de [SmartSales Agentforce Topic](deployment/salesforce/prompts/Agentforce_SmartSales_Topic.md), enregistrer, réinitialiser le simulateur et tester en Preview. Les templates Prompt Builder sont configurés dans l'organisation selon les fonctionnalités et modèles disponibles ; ils ne sont pas provisionnés automatiquement par Git.

### 9.6 Sécurité et gouvernance

| Contrôle | Règle |
|---|---|
| `expired_cycle` | Cycle expiré : revue uniquement |
| `high_fatigue_contact` | Risque de surcontact (fatigue ≥ 0,7 et action de contact) |
| `budget_sufficient_disqualification` | Disqualification d'un prospect disposant d'un budget suffisant |
| `ready_lead_review` | Prospect prêt et intéressé, pour lequel une recommandation mérite une revue |
| Validation humaine | Obligatoire ; l'approbation/refus ne déclenche aucune action commerciale |

Les entrées/sorties sont validées, le modèle PPO exporté est vérifié par SHA-256 à son chargement, les champs Lead sont lus en mode utilisateur et les permissions Salesforce restent séparées (publication technique, lecture Copilot, validation commerciale). Le LLM ne dispose d'aucun outil d'envoi ni de modification des statuts. Les instructions contenues dans les données CRM sont traitées comme des données non fiables. Les secrets et résultats locaux contenant les identifiants Salesforce ne sont pas versionnés.

Le chemin Python externe exige un jeton serveur, un fournisseur explicitement configuré et, dans Salesforce, une Named Credential HTTPS et une permission de secours séparée. Les règles du fournisseur imposent des limites et des timeouts ; les logs de l'API Copilot ne contiennent pas les prompts ou les données CRM. En cas d'indisponibilité du LLM, la recommandation PPO reste accessible. Les sorties génératives peuvent toutefois contenir des erreurs et doivent être validées par le commercial.



## 10. Démarrage du projet sous Windows

Prérequis : Python 3, Git ; Node.js et Salesforce CLI si l'intégration CRM est utilisée. Un GPU n'est pas nécessaire pour l'inférence.

```powershell
git clone https://github.com/oumaymazerrik/SmartSales-RL-Agent.git
cd SmartSales-RL-Agent

# Si l'environnement virtuel n'existe pas encore
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# Tests logiciels
.venv\Scripts\python.exe -m pytest tests -q

# Lancer l'API (terminal 1)
.venv\Scripts\python.exe -m uvicorn deployment.api.main:app --host 127.0.0.1 --port 8001
```

**Validation logicielle : 185 tests réussis** dans le dossier tests/ (un avertissement de dépréciation Starlette/httpx, sans échec). La collecte pytest à la racine inclut aussi un script expérimental à lancer dans son contexte de module ; utiliser la commande ciblée ci-dessus.

Ouvrir [Swagger UI](http://127.0.0.1:8001/docs).

| Méthode | Endpoint | Fonction |
|---|---|---|
| GET | /v4/health | État du service V4 |
| GET | /v4/model/info | Métadonnées du modèle |
| POST | /v4/predict | Prédiction à partir des six variables normalisées |
| POST | /v4/predict/crm | Construction de l'état CRM puis prédiction V4 |
| GET | /v4/copilot/health | Configuration du service LLM Python facultatif |
| POST | /v4/copilot/analyze | Analyse contextuelle du prospect et de la recommandation |
| POST | /v4/copilot/generate | Préparation de l'action autorisée par PPO |
| POST | /v4/copilot/chat | Assistance conversationnelle contextualisée |
| POST | /v4/copilot/dashboard-summary | Synthèse de faits calculés, sans invention de valeurs |

Utiliser les routes préfixées par **/v4**. Les anciennes routes sont conservées pour compatibilité et peuvent retourner le modèle V3.1.

Les routes PPO fonctionnent indépendamment du fournisseur LLM. Les routes POST Copilot Python sont désactivées sans configuration appropriée et exigent un jeton Bearer `SMARTSALES_COPILOT_TOKEN`. Pour utiliser un fournisseur local ou HTTPS distant, consulter [COPILOT.md](deployment/COPILOT.md). Le Copilot Salesforce natif ne dépend pas de ces routes pour ses requêtes génératives.

#### Démarrage rapide d'une organisation déjà configurée

Dans un premier terminal, laisser tourner FastAPI ; dans un second, ouvrir Salesforce :

```powershell
sf org list
sf org open --target-org SmartSalesDev
```

Dans Salesforce, ouvrir l'application SmartSales pour consulter un Lead ou le dashboard, ou accéder à **Agentforce Builder → SmartSales Assistant → Preview**. Si l'organisation contient déjà des snapshots valides, la démonstration native utilise ces données publiées sans dépendre du serveur local. Le serveur FastAPI est nécessaire pour recalculer une recommandation PPO depuis de nouvelles données CRM.

### Exemple : POST /v4/predict/crm

```json
{
  "lead_id": "LEAD-DEMO-001",
  "emails_opened": 3,
  "emails_replied": 1,
  "calls_answered": 1,
  "interest_score": 70,
  "available_budget": 15000,
  "product_price": 10000,
  "readiness_score": 55,
  "contacts_last_7_days": 2,
  "days_since_last_contact": 3,
  "days_remaining": 15,
  "sales_cycle_days": 30
}
```

L'API retourne l'identifiant du prospect, l'état normalisé, la version V4, l'action du modèle, les probabilités de politique, l'estimation de valeur et la décision de revue. Les contrôles signalent notamment les cycles expirés, les risques de surcontact, les disqualifications de prospects solvables et certains prospects prêts à acheter.

## 11. Démarrage de l'intégration Salesforce

Pour une nouvelle organisation, suivre le [guide d'installation Salesforce](deployment/salesforce/README.md) dans l'ordre : authentification, champs Lead, permissions, import des prospects, recommandations et dashboard.

Pour configurer l'extension native générative, suivre ensuite le [guide Einstein / Prompt Builder et Agentforce](deployment/SALESFORCE_NATIVE_COPILOT.md). La disponibilité des modèles, les licences et les droits dépendent de l'organisation.

```powershell
# Authentification si nécessaire
sf org login web --alias SmartSalesDev

# Depuis la racine : contrôler les champs et lire les prospects existants
.venv\Scripts\python.exe -m deployment.salesforce.live_connector --org SmartSalesDev --check
.venv\Scripts\python.exe -m deployment.salesforce.live_connector --org SmartSalesDev --limit 5 --simulation-only
.venv\Scripts\python.exe -m deployment.salesforce.live_connector --org SmartSalesDev --limit 1500 --simulation-only --summary
```

### Publication des recommandations (étape explicite)

```powershell
.venv\Scripts\python.exe -m deployment.salesforce.prepare_recommendations --org SmartSalesDev --limit 1500 --output deployment/salesforce/local_results/recommendations_new.csv
```

Après vérification du CSV, et uniquement si des recommandations sont à publier :

```powershell
sf data update bulk --sobject Lead --file deployment/salesforce/local_results/recommendations_new.csv --target-org SmartSalesDev --wait 10 --line-ending CRLF
```

### Simulation complète sur les 1 500 Lead

```powershell
.venv\Scripts\python.exe -m deployment.salesforce.simulate_sales_cycles --org SmartSalesDev --output deployment/salesforce/local_results/cycle_live_new
```

Après contrôle du résumé, et si le champ de résultats et les permissions ont été déployés, publier les résultats synthétiques :

```powershell
sf data update bulk --sobject Lead --file deployment/salesforce/local_results/cycle_live_new/cycle_results.csv --target-org SmartSalesDev --wait 10 --line-ending CRLF
```

### Mise à jour du graphique comparatif

```powershell
cd deployment/salesforce
sf project deploy start --manifest manifest/benchmark-ui-package.xml --target-org SmartSalesDev --wait 10
cd ../..
```

Les composants de recommandations et du dashboard doivent être préalablement installés. Les résultats locaux, les identifiants Salesforce et les informations d'authentification ne doivent pas être versionnés.

## 12. Reproductibilité des expériences

Depuis la racine, choisir de nouveaux répertoires de sortie pour ne pas remplacer les résultats existants. Il n'est pas nécessaire de réentraîner le modèle pour démarrer le projet.

```powershell
# Comparer les quatre algorithmes — entraînement CPU potentiellement long
.venv\Scripts\python.exe -m experiments.optimization.compare_v4 --steps 30000 --seeds 71 72 73 --output experiments/optimization/results/comparison_v4_new
```

Consulter aussi :
- [Simulation CRM et cohortes](crm_simulation/README.md)
- [Déploiement du modèle contextualisé](deployment/CONTEXTUAL_DEPLOYMENT.md)
- [Installation Salesforce](deployment/salesforce/README.md)
- [Métadonnées du modèle](deployment/models/contextual_model_metadata.json)

## 13. Technologies utilisées

| Couche | Technologies |
|---|---|
| Simulation et données | Python, NumPy, pandas, Gymnasium |
| Deep Reinforcement Learning | PyTorch, DQN, DDQN, VPG, PPO-Clip, GAE, behavior cloning |
| API et validation | FastAPI, Pydantic, Uvicorn, HTTPX |
| Intégration CRM | Salesforce CLI, Bulk API, SOQL, Apex, Lightning Web Components |
| Generative AI | Salesforce Agentforce, Einstein / Prompt Builder ; fournisseur Python optionnel (Ollama ou API HTTPS compatible) |
| Tests et versionnement | pytest, Apex Tests, Git, GitHub |

## 14. État du projet et limites

| Fonctionnalité | État |
|---|---|
| Environnement V4 et réactions contextuelles | Implémenté |
| Modèle PPO V4 et State Builder | Implémentés et évalués |
| Cohortes synthétiques (22 000 prospects) | Générées et évaluées |
| API FastAPI V4 | Implémentée |
| Connexion Salesforce et inférence (1 500 Lead) | Testées |
| Interface de recommandations et validation humaine | Implémentée |
| Simulation complète des cycles Salesforce | Évaluée localement sur les Lead récupérés |
| Dashboard et comparaison des quatre algorithmes | Implémentés ; derniers KPI vérifiés par lecture Apex |
| SmartSales AI Copilot (LWC + service natif) | Implémenté ; disponibilité des templates et validation des brouillons Lead à confirmer dans chaque organisation |
| Agentforce SmartSales Assistant | Action Apex déployée, comparaison PPO / Rule-based validée en Preview |
| Tests automatisés | 185 Python réussis ; 15 Apex réussis lors du dernier déploiement |
| Performance du calcul synchrone des KPI | À optimiser : environ 12,97 s de CPU mesurés pour 1 500 Leads, au-delà du budget synchrone nominal de 10 s malgré le succès du diagnostic |
| Benchmark équilibré à budget long pour les quatre algorithmes | Perspective |
| Hébergement permanent de l'API, monitoring de production | Perspective |
| Validation sur des interactions et conversions commerciales réelles | Non réalisée |

SmartSales est un **prototype de bout en bout**, adapté à une démonstration académique. Il n'est pas un service commercial autonome. Les dynamiques des prospects sont paramétrées dans le simulateur et non calibrées sur un historique réel de ventes. Les chiffres ne garantissent pas une performance commerciale en production. L'approbation humaine ne déclenche pas automatiquement une action ni une mise à jour de l'état : une boucle de feedback réelle constituerait une prochaine étape.

### Feuille de route

- Évaluer systématiquement les cinq types de brouillons génératifs sur des Leads valides et bloqués, et tester les tentatives d'injection et les hallucinations dans l'organisation.
- Améliorer la mise à disposition des KPI via un agrégat calculé en arrière-plan et actualisé, tout en conservant les droits d'accès et la fraîcheur des résultats. Le calcul actuel est limité à 2 000 Leads synthétiques accessibles.
- Comparer les quatre algorithmes sur des budgets et méthodes d'initialisation équivalents, avec davantage de graines et une analyse de variabilité.
- Conteneuriser et héberger l'API d'inférence avec une passerelle sécurisée, des métriques de santé, un suivi de latence et une surveillance de dérive du modèle.
- Évaluer sur des données CRM autorisées, anonymisées et représentatives, avant toute utilisation opérationnelle ; mesurer les résultats hors simulation et intégrer le retour des commerciaux.

## 15. Auteur

**Oumayma Zerrik** — Master Big Data & Internet of Things.

Dépôt : [oumaymazerrik/SmartSales-RL-Agent](https://github.com/oumaymazerrik/SmartSales-RL-Agent).
