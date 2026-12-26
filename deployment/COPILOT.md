# SmartSales AI Copilot — V4

> Mise à jour : le chemin principal dans Salesforce utilise maintenant [Einstein / Prompt Builder et Agentforce](SALESFORCE_NATIVE_COPILOT.md). Les instructions ci-dessous concernent le chemin Python externe facultatif, notamment le mode local. Pour autoriser le secours HTTPS dans le LWC, assigner explicitement `SmartSales_External_Fallback` ; sans ce droit, aucune donnée n'est envoyée au fournisseur externe par Apex.

## Architecture et audit

Le simulateur `experiments/optimization/sales_env_contextual.py` conserve six variables normalisées, cinq actions, transitions stochastiques et reward shaping. L'API `contextual.py` charge le checkpoint exporté `ppo_contextual_v4.pth` en mode inférence, vérifie son SHA-256, dimensions/mapping et paramètres finis. `state_builder.py` conserve les entrées CRM et les formules originales. Les routes V3.1 et V4 préexistantes restent inchangées.

```mermaid
flowchart LR
    SF[Salesforce Lead] --> SB[State Builder]
    SB --> PPO[PPO V4 - checkpoint intact]
    PPO --> GUARD[Flags / blocage]
    GUARD --> UI[LWC recommandation et validation]
    GUARD --> COP[Copilot en lecture seule]
    COP --> LLM[Ollama ou API distante]
    LLM --> COP
    COP --> UI
    UI --> HUMAN[Commercial : décision finale]
    HUMAN --> REVIEW[Enregistrement de la décision uniquement]
```

`copilot.py` recalcule l'inférence V4 depuis les entrées CRM, sans accepter une action ni des probabilités provenant du client. Le résultat du PPO est renvoyé indépendamment de la réponse générative. Un flag de sécurité ou un refus humain limite le Copilot à l'analyse interne. Disqualify produit un rapport interne et ne change jamais le statut. L'analyse n'est pas une explication causale des poids PPO. Les probabilités représentent une distribution d'actions, pas des probabilités de conversion.

## Configuration PowerShell (depuis la racine)

Le service est désactivé par défaut. Aucun secret n'est inclus dans Git. Les fournisseurs ne sont pas nécessaires pour les tests.

```powershell
.\.venv\Scripts\Activate.ps1
# Jeton aléatoire pour le développement local; conserver secrètement.
$env:SMARTSALES_COPILOT_TOKEN = python -c "import secrets; print(secrets.token_urlsafe(32))"
$env:SMARTSALES_LLM_PROVIDER = 'ollama'
$env:SMARTSALES_LLM_URL = 'http://127.0.0.1:11434'
$env:SMARTSALES_LLM_MODEL = 'qwen2.5:3b'
# Installer Ollama séparément si absent, puis dans un autre terminal :
ollama pull qwen2.5:3b
ollama serve # seulement si le service Ollama ne tourne pas déjà
# Dans le terminal configuré :
python -m uvicorn deployment.api.main:app --host 127.0.0.1 --port 8001
```

Mode distant facultatif : définir `SMARTSALES_LLM_PROVIDER=openai-compatible`, `SMARTSALES_LLM_URL` (base HTTPS compatible, par exemple le chemin `/v1` de votre fournisseur), `SMARTSALES_LLM_MODEL`, `SMARTSALES_LLM_API_KEY` et **explicitement** `SMARTSALES_ALLOW_REMOTE_LLM=true`. Choisir un modèle compatible avec les réponses JSON. Ne pas stocker le jeton ou la clé dans le README, Git, les logs ou le LWC. Le mode distant retire l'identifiant Lead, la société, le poste et l'historique du prompt; ne saisir aucune donnée personnelle dans les questions. Les métriques de vente numériques restent transmises : faire valider la politique de traitement et le contrat du fournisseur avant usage réel. Ollama n'accepte qu'une URL loopback HTTP.

## API

Tous les POST nécessitent `Authorization: Bearer <SMARTSALES_COPILOT_TOKEN>`. Les requêtes Lead prennent `crm` (les 12 champs V4), `company`, `role`, `history` (maximum 10 entrées), `review_status` (Pending/Approved/Refused) et `question` facultatifs. En réponse : `prediction` intacte, `status`, `mode`, `draft` (analysis/content/limitations) ou null, `message`.

| Route | Usage |
|---|---|
| GET `/v4/copilot/health` | Configuration du fournisseur et authentification; pas une sonde réseau réelle |
| POST `/v4/copilot/analyze` | Analyse contextuelle, aucun contenu de contact |
| POST `/v4/copilot/generate` | Brouillon selon l'action PPO; refusé si flag ou refus humain |
| POST `/v4/copilot/chat` | Question contextuelle sur l'action autorisée |
| POST `/v4/copilot/dashboard-summary` | Sélection de faits calculés par Apex et à partir des rapports locaux |

Dans le même terminal configuré (ou transmettre le jeton à un second terminal sans l'afficher publiquement) :

```powershell
$headers = @{ Authorization = "Bearer $env:SMARTSALES_COPILOT_TOKEN" }
$crm = (python -m deployment.salesforce.adapter --payload-only | Out-String | ConvertFrom-Json)
$body = @{ crm = $crm; review_status = 'Pending' } | ConvertTo-Json -Depth 8
Invoke-RestMethod http://127.0.0.1:8001/v4/copilot/health
Invoke-RestMethod http://127.0.0.1:8001/v4/copilot/analyze -Method Post -Headers $headers -ContentType 'application/json' -Body $body
Invoke-RestMethod http://127.0.0.1:8001/v4/copilot/generate -Method Post -Headers $headers -ContentType 'application/json' -Body $body
python -m pytest tests -q
```

## Salesforce : deux modes distincts

**Localhost (sans déploiement cloud)** : Salesforce ne peut pas joindre le localhost du PC. Le connecteur `copilot_connector.py` réutilise Salesforce CLI et le mapping existant pour lire un Lead et interroger l'API locale. Il affiche le résultat dans le terminal, sans publier dans Salesforce. Il n'accède pas à l'historique des Tasks; l'interface HTTPS ci-dessous le fait si autorisé.

```powershell
sf org list
python -m deployment.salesforce.copilot_connector --org SmartSalesDev --lead-id <ID_LEAD> --mode analyze
```

**LWC interactif** : héberger FastAPI derrière une passerelle HTTPS avec certificat valide, authentification, limites de taille/rate limiting et journalisation sans corps de requêtes. Ne jamais exposer sans protection les routes PPO préexistantes : limiter la passerelle aux seules routes Copilot requises. Utiliser un fournisseur LLM disponible depuis ce serveur; Ollama doit tourner sur le même hôte ou réseau interne configuré de manière sécurisée (le connecteur actuel impose loopback). Aucun tunnel public n'est créé automatiquement.

1. Dans Salesforce Setup, créer une External Credential (Custom Authentication, named principal), avec un paramètre secret pour le bearer token, et un en-tête `Authorization: Bearer ...` mappé à ce paramètre. Créer la Named Credential `SmartSales_Copilot` pointant vers la base HTTPS du serveur. Configurer l'accès au principal par Permission Set. Ne jamais mettre le secret dans Apex ou dans le navigateur.
2. Depuis `deployment/salesforce`, valider puis déployer explicitement après configuration et approbation. Les métadonnées des Named/External Credentials sont volontairement spécifiques à l'organisation et ne sont pas dans le manifest.

```powershell
Set-Location deployment/salesforce
sf project deploy validate --manifest manifest/copilot-package.xml --target-org SmartSalesDev --test-level RunSpecifiedTests --tests SmartSalesCopilotTest --tests SmartSalesDashboardTest
sf project deploy start --manifest manifest/copilot-package.xml --target-org SmartSalesDev --test-level RunSpecifiedTests --tests SmartSalesCopilotTest --tests SmartSalesDashboardTest
sf org assign permset --name SmartSales_Copilot --target-org SmartSalesDev
```

3. Conserver les Permission Sets préexistants pour les champs du Lead et le dashboard; accorder uniquement les droits nécessaires. Ajouter ou vérifier le composant `smartSalesRecommendation` sur la fiche Lead, et `smartSalesDashboard` sur l'App Page. Le Copilot est un enfant du composant Lead. L'interface ne dispose d'aucun appel d'envoi d'email, de modification de Lead.Status, ou d'exécution d'action. Les boutons d'approbation/refus d'origine restent indépendants et utilisent Lightning Data Service.
4. Générer une recommandation récente avec le connecteur existant. Tester analyse, génération, refus, flags, obsolescence, arrêt du LLM et permissions d'un utilisateur limité. Vérifier également que les champs d'identité standard Company/Title sont lisibles. Les métadonnées Task (date, statut et type) sont facultatives et l'accès respecte le mode utilisateur.

Le dashboard conserve actions, flags, résultats simulés, comparaison contrôlée DQN/DDQN/VPG/PPO et référence PPO déployée. Priorités : top 10 des recommandations Demo/Call non bloquées en attente, cycle actif, budget suffisant, intérêt et readiness ≥ 70 et fatigue < 0,7. Classement par somme intérêt + readiness, égalités dans l'ordre Id. Les prospects fatigue ≥ 0,7 sont comptés indépendamment de l'action. La lecture du dashboard reste limitée aux 2 000 Leads synthétiques accessibles. Les identifiants du classement ne sont pas transmis au modèle. Le LLM choisit des identifiants de faits, jamais des chiffres ou statistiques libres; les textes affichés sont calculés côté Python à partir de l'agrégat Apex authentifié et des rapports historiques. Si le fournisseur échoue, les faits sont affichés sans sélection IA.

## Agentforce : étude et statut

Voie possible : une action Agentforce invocable Apex appelant uniquement une méthode de lecture/assistance PPO ou une API cataloguée. Ne pas autoriser les actions génériques de création/modification ni les actions d'envoi. L'agent doit citer le résultat PPO et demander une intervention humaine; ses sorties ne doivent pas servir à recalculer la politique. Voir [Custom actions Apex](https://developer.salesforce.com/docs/ai/agentforce/guide/agent-invocablemethod.html) et [Named Credentials](https://developer.salesforce.com/docs/platform/apex-dev/references/apex-dev/apex-callouts-named-credentials.html).

La CLI expose les commandes Agentforce, mais la vérification de cette organisation n'a pas pu aboutir : après désactivation du fichier log (`SF_DISABLE_LOG_FILE=true`) pour contourner une restriction d'écriture, la lecture des métadonnées Bot a échoué avec `DomainNotFoundError` et `MyDomainResolverTimeoutError`. Cela ne prouve pas que l'organisation a été supprimée. Vérifier dans Setup les fonctionnalités Agentforce/Agent Builder, les licences, permissions et la disponibilité d'un agent; aucun agent Agentforce ni clé n'est créé par ce changement. Le Copilot LWC n'en dépend pas.

## Sécurité, validation et limites

- Accès Salesforce en `WITH USER_MODE`, partage des enregistrements conservé, secrets serveur, timeout HTTP, redirections désactivées et structure Pydantic stricte. Les logs contiennent uniquement l'opération et son statut, jamais les prompts ou données CRM.
- Instructions système séparées des données JSON, pas de tools ni d'accès opérationnel pour le LLM. Une injection dans les données ne peut pas transformer le LLM en moteur de décision ou lui donner des permissions Salesforce. Les brouillons demeurent du texte non fiable : les hallucinations et tentatives d'injection ne peuvent pas être totalement éliminées. Le commercial doit vérifier les affirmations; aucune promesse commerciale n'est automatiquement validée.
- Chat par questions indépendantes, transcript temporaire dans le LWC, pas de mémoire persistante, pas d'envoi automatique. Historique limité aux informations accessibles. Les priorités sont des critères explicites et non une seconde politique RL.
- Les tests Python utilisent un faux fournisseur; aucun appel payant. `python -m pytest tests -q` : 182 tests réussis (171 existants + 11 Copilot). La collecte sans chemin de test rencontre un import relatif historique dans `experiments/optimization/test_policies.py`; utiliser le dossier `tests` pour la suite applicative. Le test Apex utilise un HttpCalloutMock. L'installation réelle du LLM, la compilation Salesforce, l'accès Named Credential et le rendu en org restent à vérifier après déploiement autorisé. Les conversions restent simulées et ne démontrent pas un gain sur des données réelles.
