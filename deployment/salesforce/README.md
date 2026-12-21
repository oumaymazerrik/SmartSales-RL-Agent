# Connexion Salesforce Developer Edition — lecture seule

Le connecteur utilise une organisation Salesforce authentifiée et interroge l'objet `Lead` avec SOQL. Il alimente le State Builder puis le modèle PPO V4 via l'API FastAPI locale. Aucun Lead, email, appel ou rendez-vous n'est créé ni modifié.

## 1. Installer et connecter Salesforce CLI

Sous Windows, installer [Salesforce CLI](https://developer.salesforce.com/docs/platform/sfdx-setup/guide/sfdx-setup-install-cli.html) (ou utiliser npm si Node.js est déjà installé). Dans PowerShell :

```powershell
npm.cmd install --global @salesforce/cli
sf --version
sf org login web --alias SmartSalesDev
```

Se connecter à son Developer Edition dans le navigateur, puis autoriser Salesforce CLI. Pour vérifier la connexion sans afficher de jeton :

```powershell
sf data query --target-org SmartSalesDev --query "SELECT Id FROM Lead LIMIT 1"
```

Ne pas copier les identifiants ni les jetons dans le projet ou dans Git. Ne pas utiliser une autre organisation sans autorisation.

## 2. Vérifier les champs du CRM

Depuis la racine du projet, vérifier le mapping fourni :

```powershell
.venv\Scripts\python.exe -m deployment.salesforce.live_connector --org SmartSalesDev --check
```

Les noms de champs du fichier `field_mapping.example.json` sont proposés, pas présumés existants dans Salesforce. Utiliser les champs réels équivalents s'ils existent. Sinon, dans Setup → Object Manager → Lead → Fields & Relationships, créer les champs nécessaires avec les droits de lecture appropriés. Aucun champ n'est créé automatiquement par ce connecteur.

| API name proposé | Type | Contrainte du State Builder |
|---|---|---|
| `Id` | Identifiant standard | Obligatoire |
| `Emails_Opened__c` | Number (0 décimale) | ≥ 0 |
| `Emails_Replied__c` | Number (0 décimale) | ≥ 0 |
| `Calls_Answered__c` | Number (0 décimale) | ≥ 0 |
| `Interest_Score__c` | Number | 0 à 100 |
| `Available_Budget__c` | Currency | ≥ 0 |
| `Product_Price__c` | Currency | > 0, même devise que le budget |
| `Readiness_Score__c` | Number | 0 à 100 |
| `Contacts_Last_7_Days__c` | Number (0 décimale) | ≥ 0 |
| `Days_Since_Last_Contact__c` | Number (0 décimale) | ≥ 0 |
| `Days_Remaining__c` | Number (0 décimale) | ≥ 0 |
| `Sales_Cycle_Days__c` | Number (0 décimale) | > 0 |

Ne pas remplir arbitrairement les valeurs manquantes. Les compteurs d'activité devront provenir des activités commerciales réellement suivies, les scores d'une méthode définie et les délais du cycle de vente. Un Lead sans valeur numérique valide est ignoré et signalé, sans recommandation. Pour un test technique dans Developer Edition, des Leads de démonstration explicitement identifiés comme tels peuvent être utilisés ; leurs résultats ne constituent pas une validation commerciale sur données réelles.

Pour adapter les noms, copier le fichier exemple vers un fichier de mapping local, puis ajouter `--mapping chemin/vers/mapping.json` aux commandes ci-dessous.

### Installation automatique des champs et import des 500 Leads de simulation

Uniquement dans la Developer Edition de test `SmartSalesDev`. Le sous-projet Salesforce DX `force-app` contient les 11 champs métier, un champ texte supplémentaire `SmartSales_Simulation_Id__c` (identifiant externe unique, réservé à la simulation) et un permission set pour lire et renseigner ces champs. Vérifier d'abord que les noms proposés ne sont pas déjà utilisés dans Setup : le contrôle de lecture ne distingue pas un champ inexistant d'un champ inaccessible. Le déploiement ne modifie pas les layouts. Si des champs existent déjà, vérifier leurs définitions avant de déployer.

Depuis la racine du dépôt, ouvrir le sous-projet Salesforce :

```powershell
Set-Location deployment/salesforce
sf project deploy start --source-dir force-app --target-org SmartSalesDev --dry-run --wait 10
```

Si la validation est réussie (et après vérification des champs existants), déployer et attribuer le permission set à l'utilisateur connecté :

```powershell
sf project deploy start --source-dir force-app --target-org SmartSalesDev --wait 10
sf org assign permset --name SmartSales_Simulation --target-org SmartSalesDev
Set-Location ../..
.venv\Scripts\python.exe -m deployment.salesforce.live_connector --org SmartSalesDev --check
```

Si `fields_verified` est retourné, importer le CSV fourni depuis la racine du dépôt :

```powershell
sf data upsert bulk --sobject Lead --file deployment/salesforce/data/synthetic_leads_500.csv --external-id SmartSales_Simulation_Id__c --target-org SmartSalesDev --wait 10 --line-ending CRLF
sf data query --target-org SmartSalesDev --query "SELECT COUNT() FROM Lead WHERE SmartSales_Simulation_Id__c != null"
```

Les 500 lignes proviennent de `outputs_diverse_v3` : 350 standards (50 par scénario) et 150 spéciales (15 par scénario), sélection déterministe graine 73. Il s'agit d'un échantillon de couverture de cas, pas d'un échantillon représentatif de clients réels. Les profils sont fictifs avec noms, entreprises, fonctions et villes plausibles, une adresse non distribuable `@example.invalid`, des sites `.example.invalid` et aucun téléphone. Les champs de refus de contact dépendent des permissions dans l'organisation. Le marquage de simulation est conservé dans l'identifiant externe et la description. Désactiver ou vérifier les éventuelles automatisations d'envoi et autres workflows dans cette organisation avant l'import. L'upsert utilise l'identifiant externe unique : une répétition du même import met à jour uniquement les mêmes Leads de simulation. Elle ne doit pas être lancée dans une organisation de production. Vérifier le statut du job et le nombre de lignes traitées/échouées avant de continuer.

Pour régénérer le CSV :

```powershell
.venv\Scripts\python.exe -m deployment.salesforce.prepare_simulation_import
```

La cohorte V2 complète (5 000 standards + 500 cas spéciaux) est également
disponible dans `data/synthetic_leads_5500.csv` :

```powershell
.venv\Scripts\python.exe -m deployment.salesforce.prepare_simulation_import --cohort v2
sf org list limits --target-org SmartSalesDev
```

Vérifier `DataStorageMB` avant d'importer. Les 5 500 Leads demandent environ
11 Mo de stockage (et le pilote existant environ 1 Mo). Une Developer Edition
standard peut ne pas avoir assez de place. Ne lancer l'import complet que si
le quota restant est suffisant. Dans ce cas :

```powershell
sf data upsert bulk --sobject Lead --file deployment/salesforce/data/synthetic_leads_5500.csv --external-id SmartSales_Simulation_Id__c --target-org SmartSalesDev --wait 10 --line-ending CRLF
sf data query --target-org SmartSalesDev --query "SELECT COUNT() FROM Lead WHERE SmartSales_Simulation_Id__c LIKE 'SMARTSALES-DIV-%'"
```

Les identifiants V2 (`SMARTSALES-DIV-...`) sont distincts du pilote V3
(`SMARTSALES-DIV3-...`). L'import complet conserve donc les 500 Leads pilotes
et ajoute 5 500 Leads V2, soit 6 000 au total si l'organisation les accepte.

### Option adaptée au quota de 5 Mo : 1 000 Leads V2 supplémentaires

Utiliser `data/synthetic_leads_1000.csv` (700 standards, 300 cas spéciaux, tous
les 17 groupes de scénarios couverts). Cet échantillon est inclus dans la
cohorte V2 complète et ne chevauche pas le pilote V3. Si environ 4 Mo sont
encore disponibles, l'import demande environ 2 Mo et conserve le pilote.

```powershell
.venv\Scripts\python.exe -m deployment.salesforce.prepare_simulation_import --cohort v2-sample
sf data upsert bulk --sobject Lead --file deployment/salesforce/data/synthetic_leads_1000.csv --external-id SmartSales_Simulation_Id__c --target-org SmartSalesDev --wait 10 --line-ending CRLF
sf data query --target-org SmartSalesDev --query "SELECT COUNT() FROM Lead WHERE SmartSales_Simulation_Id__c != null"
```

Après vérification des 1 500 Leads et démarrage de FastAPI, tester cinq
recommandations détaillées, puis agréger les actions PPO sur la base importée :

```powershell
.venv\Scripts\python.exe -m deployment.salesforce.live_connector --org SmartSalesDev --limit 5 --simulation-only
.venv\Scripts\python.exe -m deployment.salesforce.live_connector --org SmartSalesDev --limit 1500 --simulation-only --summary
```

Le second test distingue action brute, action en attente de validation humaine,
cas bloqués et données invalides. Il ne modifie aucun Lead. Ce sont des tests
d'intégration et non des taux de conversion observés.

Pour ne tester que les Leads importés après démarrage de FastAPI :

```powershell
.venv\Scripts\python.exe -m deployment.salesforce.live_connector --org SmartSalesDev --limit 5 --simulation-only
```

Les fichiers de métadonnées et le CSV sont préparés localement. Leur déploiement et l'import doivent être exécutés et vérifiés dans l'organisation authentifiée.

### Renommer les Leads déjà importés

Pour remplacer les anciens noms `SIMULATION ...` sans changer les identifiants, les données métier ou les recommandations déjà publiées, lancer depuis la racine :

```powershell
.venv\Scripts\python.exe -m deployment.salesforce.prepare_identity_update --org SmartSalesDev
```

Le script détecte les champs modifiables de l'objet Lead, lit seulement les Leads marqués comme simulation SmartSales, vérifie leur identifiant et leur description synthétique, puis écrit un CSV de mise à jour des seules informations de profil. Les champs de refus de contact sont inclus uniquement s'ils sont disponibles et modifiables. Vérifier que `prepared` correspond au nombre de Leads attendu (1 500). Vérifier les éventuels workflows de l'organisation avant la mise à jour. Après contrôle du CSV :

```powershell
sf data update bulk --sobject Lead --file deployment/salesforce/local_results/lead_identities.csv --target-org SmartSalesDev --wait 10 --line-ending CRLF
```

Le CSV de mise à jour cible les Id Salesforce existants, ne crée pas de Leads, ne change pas les 11 entrées du State Builder, ne réinitialise ni les recommandations ni les décisions humaines et ne remplace pas la description synthétique. Aucun email ou appel réel n'est effectué. L'export refuse d'écraser un fichier existant ; utiliser `--output` avec un autre chemin pour un nouveau lot.

## 3. Tester la recommandation

Terminal 1 :

```powershell
.venv\Scripts\python.exe -m uvicorn deployment.api.main:app --host 127.0.0.1 --port 8001
```

Terminal 2 :

```powershell
.venv\Scripts\python.exe -m deployment.salesforce.live_connector --org SmartSalesDev --limit 5
```

Le résultat contient l'identifiant du Lead, son statut de validation et la recommandation V4, sans afficher les données métier brutes. `--lead-id` permet de cibler un Lead spécifique avec son Id Salesforce à 15 ou 18 caractères. Aucune écriture Salesforce n'est effectuée ; les actions restent soumises à validation humaine. Les probabilités PPO ne mesurent pas la probabilité de conversion.

## 4. Interface Lightning sur une fiche Lead

Le parcours de lecture a été vérifié par l'utilisatrice sur 1 500 Leads simulés : 1 500 prédictions V4 reçues, aucune donnée invalide, 65 cas à examiner. Le composant `SmartSales - Recommandation PPO` affiche un instantané des recommandations, les cinq probabilités, l'état normalisé et les alertes. Les boutons enregistrent la décision humaine, jamais une action commerciale. Pas de tunnel, d'URL publique ou d'appel Salesforce vers `localhost` : le calcul se fait côté FastAPI local, puis un CSV est préparé pour Salesforce.

### Déployer uniquement les nouveaux composants

Dans la Developer Edition de test, depuis la racine :

```powershell
cd deployment/salesforce
sf project deploy start --manifest manifest/recommendations-package.xml --target-org SmartSalesDev --dry-run --wait 10
```

Après validation réussie et vérification de l'absence de champs homonymes :

```powershell
sf project deploy start --manifest manifest/recommendations-package.xml --target-org SmartSalesDev --wait 10
sf org assign permset --name SmartSales_Recommendations --target-org SmartSalesDev
cd ../..
```

Le permission set de simulation initial reste nécessaire pour lire les 11 variables métier. Le nouveau permission set fournit les droits sur le snapshot et le statut de validation. Le manifeste ne redéploie pas les anciens champs.

### Générer et publier cinq recommandations de test

Laisser FastAPI actif sur le port 8001. Le programme suivant lit uniquement des Leads avec identifiant de simulation, ignore toutes les recommandations déjà enregistrées ou examinées et crée un fichier local (sans écriture Salesforce). Il ajoute au résultat un instantané des entrées et une date de calcul. Lancer une première fois :

```powershell
.venv\Scripts\python.exe -m deployment.salesforce.prepare_recommendations --org SmartSalesDev --limit 5 --output deployment/salesforce/local_results/recommendations_preview.csv
```

Si le fichier contient cinq recommandations valides, appliquer la mise à jour après avoir vérifié que les fiches de test n'ont pas changé entre-temps :

```powershell
sf data update bulk --sobject Lead --file deployment/salesforce/local_results/recommendations_preview.csv --target-org SmartSalesDev --wait 10 --line-ending CRLF
```

Cette commande met à jour uniquement le champ `SmartSales_Recommendation__c` des Leads existants ; elle n'écrit pas les données métier ni le statut d'approbation. Ne pas réutiliser un ancien CSV après examen humain. Les résultats locaux sont exclus de Git. Le mode d'export refuse d'écraser un fichier existant. Pour un prochain lot, utiliser un autre nom de fichier. Vérifier le quota avant de publier de grands lots : les 1 500 Leads existants utilisent déjà une partie des 5 Mo.

### Ajouter le composant à la page

Dans Salesforce, ouvrir l'onglet Leads et une fiche simulée ayant une recommandation, puis :

1. Roue dentée → Edit Page (Modifier la page).
2. Dans Lightning App Builder, trouver **SmartSales - Recommandation PPO** dans les composants personnalisés.
3. Glisser le composant dans la colonne principale, enregistrer puis activer pour l'application de test.
4. Revenir à la fiche. Vérifier les probabilités, les six états et le statut. Tester Approuver ou Refuser sur un Lead fictif. Une recommandation bloquée ou obsolète ne peut pas être approuvée. La décision est une simple mise à jour de statut ; aucun email, appel, démo ou disqualification n'est exécuté.

L'interface est un prototype à validation locale et humaine pour la Developer Edition. Les contrôles visuels ne constituent pas une politique d'autorisation serveur : avant production, séparer les droits de publication et de validation, définir une instruction d'audit, un processus sûr de recalcul et une intégration OAuth/API sécurisée. Le déploiement et le rendu du LWC doivent encore être vérifiés dans l'organisation.

## 5. Tableau de bord Salesforce global

`SmartSales - Tableau de bord` est un LWC de page d'application avec un contrôleur Apex en lecture seule. Il interroge les Leads `SMARTSALES-` accessibles à l'utilisateur, par lots internes SOQL et avec contrôle des droits. Il agrège les instantanés V4 réellement publiés (pas des chiffres codés en dur), les décisions humaines actuelles, les alertes et les fiches manquantes, invalides ou obsolètes. La limite explicite est 2 000 Leads ; le tableau de bord indique si ses données sont tronquées. Les 1 500 Leads de la démonstration entrent dans ce périmètre.

Le dernier résultat d'inférence rapporté par l'utilisatrice sur les 1 500 Leads était Email 342, Call 179, Demo 330, Wait 326, Disqualify 323, dont 65 nécessitant un examen supplémentaire. Le tableau de bord lit les données publiées en temps réel à chaque actualisation (et peut donc afficher des totaux différents si tous les snapshots n'ont pas été publiés ou si les données ont changé). Il ne considère jamais une approbation comme une exécution. Les emails et appels réellement effectués manuellement ne sont pas encore instrumentés ; aucune action automatique n'est lancée et le taux de conversion réel n'est pas mesuré.

Depuis la racine, valider puis déployer uniquement les composants du tableau de bord :

```powershell
cd deployment/salesforce
sf project deploy start --manifest manifest/dashboard-package.xml --target-org SmartSalesDev --dry-run --wait 10 --test-level RunSpecifiedTests --tests SmartSalesDashboardTest
```

Si la validation réussit :

```powershell
sf project deploy start --manifest manifest/dashboard-package.xml --target-org SmartSalesDev --wait 10 --test-level RunSpecifiedTests --tests SmartSalesDashboardTest
sf org assign permset --name SmartSales_Dashboard --target-org SmartSalesDev
cd ../..
```

Dans Setup → Lightning App Builder → New → App Page, nommer la page **SmartSales Dashboard**, choisir une colonne, glisser **SmartSales - Tableau de bord** dans la zone principale, enregistrer puis activer et ajouter l'onglet à l'application Sales. La permission de classe est fournie par `SmartSales_Dashboard` ; les permissions sur les champs et l'objet Lead restent celles déjà attribuées par les deux permission sets précédents. Le composant peut également être placé sur une Home Page Lightning. Les tests Apex et le rendu réel ne peuvent être validés qu'au déploiement dans Salesforce.

## 6. Cycles commerciaux et réactions simulés

Cette étape applique le simulateur `SalesEnvContextual` aux 1 500 états initiaux issus du State Builder. Chaque prospect reçoit une paire d'épisodes fictifs, PPO V4 brut (réseau gelé) et Rule-Based, avec la même graine par prospect. À chaque étape, l'environnement choisit une réaction positive/neutre/négative pour Email, Call et Demo, actualise les six variables et retourne le résultat terminal. Wait et Disqualify n'ont pas de réaction de contact. Un cycle déjà expiré est comptabilisé séparément, sans action. Les traces locales contiennent actions, réactions, état avant/après et récompense.

Les résultats sont des simulations contrefactuelles automatiques, indépendantes du workflow d'approbation humaine. Ils ne modifient pas les champs métier, les recommandations ou les décisions humaines, n'envoient aucun message et ne déclenchent aucun appel, ni conversion réelle. Les états finaux sont stockés dans un champ distinct. Une fiche dont les entrées ont changé après calcul est exclue des statistiques actuelles jusqu'au recalcul.

### Résultat de référence local (mêmes 1 500 profils importés)

| Indicateur | PPO | Rule-Based |
|---|---:|---:|
| Prospects | 1500 | 1500 |
| Convertis simulés | 629 | 546 |
| Conversion sur tous les prospects | 41,93% | 36,40% |
| Conversion sur cycles actifs seulement | 43,23% | 37,53% |
| Déjà expirés | 45 | 45 |
| Abandons | 1 | 29 |
| Timeout après simulation | 473 | 435 |
| Disqualifications justifiées | 352 | 445 |

Le rapport de référence est `crm_simulation/results/salesforce_demo_summary.json`. Il a été calculé sur les CSV locaux de 500 et 1000 prospects, pas sur une nouvelle lecture Salesforce, et les chiffres peuvent changer si les entrées CRM ont changé. Pour reproduire localement :

```powershell
.venv\Scripts\python.exe -m deployment.salesforce.simulate_sales_cycles --local-demo --output deployment/salesforce/local_results/cycle_demo_v2
```

### Déployer le champ et les droits avant de redéployer le dashboard

Depuis la racine :

```powershell
cd deployment/salesforce
sf project deploy start --manifest manifest/cycle-fields-package.xml --target-org SmartSalesDev --wait 10
sf org assign permset --name SmartSales_Cycles --target-org SmartSalesDev
```

Vérifier le succès des deux commandes. Ce prérequis s'applique également aux nouvelles installations du dashboard et de l'interface de recommandation. Puis valider le nouveau contrôleur et les composants :

```powershell
sf project deploy start --manifest manifest/cycle-ui-package.xml --target-org SmartSalesDev --dry-run --wait 10 --test-level RunSpecifiedTests --tests SmartSalesDashboardTest
```

Si le dry-run réussit :

```powershell
sf project deploy start --manifest manifest/cycle-ui-package.xml --target-org SmartSalesDev --wait 10 --test-level RunSpecifiedTests --tests SmartSalesDashboardTest
cd ../..
```

Sur une organisation déjà configurée, inutile de modifier les pages Lightning : les bundles existants sont redéployés. Les nouveaux tests Apex restent à exécuter contre Salesforce.

### Calculer sur les véritables fiches simulées et publier les résultats

```powershell
.venv\Scripts\python.exe -m deployment.salesforce.simulate_sales_cycles --org SmartSalesDev --output deployment/salesforce/local_results/cycle_live_v1
sf org list limits --target-org SmartSalesDev
```

Le résultat est calculé à partir des données réelles des Leads de test, et le script exige 1 500 fiches (ou le nombre explicite donné avec `--expected`). L'export est local, sans mise à jour Salesforce. Vérifier la couverture et les quotas de stockage avant de publier. Le CSV cible uniquement les Id existants et le champ résultat de simulation. Ne jamais l'utiliser dans une autre organisation ni réimporter un résultat obsolète après des modifications CRM. Si le quota ou les conditions d'org ne permettent pas de tout publier, conserver le rapport local.

```powershell
sf data update bulk --sobject Lead --file deployment/salesforce/local_results/cycle_live_v1/cycle_results.csv --target-org SmartSalesDev --wait 10 --line-ending CRLF
```

Actualiser le dashboard et la fiche Lead. Le dashboard distingue conversion simulée sur tous les prospects et conversion parmi les cycles actifs, nombre d'actions fictives et nombre de prospects distincts par action. Les résultats réels ne sont pas mesurés. Les exports sont conservés dans `local_results` (hors Git) : `summary.json`, `episodes.jsonl`, `reaction_traces.jsonl` et, en mode Salesforce uniquement, `cycle_results.csv`.

## 7. Étude comparative DQN / DDQN / VPG / PPO sur V4

Le benchmark contrôlé entraîne les quatre agents à partir de poids aléatoires
sur le même environnement contextual V4, six états, cinq actions, budget
de transitions identique, gamma 0,99 et shaping 8. En évaluation, les agents
sont greedy, le shaping est désactivé comme dans les évaluations de cycles,
et les mêmes 1 500 profils de démonstration ainsi que les mêmes graines par
prospect servent à tous les agents. La conversion brute inclut les cycles
déjà expirés dans le dénominateur (sans action). Les coûts et rewards sont en
unités du simulateur. Les taux et écarts-types sont calculés sur les graines
d'entraînement, pas sur les actions individuelles.

Le PPO déjà déployé (100 000 transitions, warm start, sélection de checkpoint)
est affiché séparément comme référence, de même que Rule-Based. Il n'est pas
une ligne de la comparaison à budget égal. On ne force pas la couverture des
cinq actions : une action ignorée est une faiblesse mesurable du modèle.

Depuis la racine, pour une nouvelle expérience :

```powershell
.venv\Scripts\python.exe -m experiments.optimization.compare_v4 --steps 30000 --seeds 71 72 73 --output experiments/optimization/results/comparison_v4_30000 --publish-dashboard
```

Pour une étude plus longue, utiliser `--steps 100000` et un nouveau nom de
dossier. Ajouter `--org SmartSalesDev` pour lire les Leads simulés actuels.
Les résultats sont exportés en JSON et en poids PyTorch. Le module LWC
`benchmarkData.js` est généré à partir du rapport agrégé, non de valeurs
supposées, et doit être redéployé lors de toute nouvelle expérience. Il indique
la source, les graines et le budget de formation. Il ne se recalcule pas via le
bouton Actualiser, qui recharge uniquement les statistiques des Leads.

Si la page existante avec les cycles simulés est déjà déployée et fonctionnelle,
seul son LWC doit être redéployé :

```powershell
cd deployment/salesforce
sf project deploy start --manifest manifest/benchmark-ui-package.xml --target-org SmartSalesDev --dry-run --wait 10
sf project deploy start --manifest manifest/benchmark-ui-package.xml --target-org SmartSalesDev --wait 10
cd ../..
```

Exécuter la deuxième commande seulement après réussite de la validation.
Aucune mise à jour de Lead ni modification de la page Lightning n'est nécessaire.
