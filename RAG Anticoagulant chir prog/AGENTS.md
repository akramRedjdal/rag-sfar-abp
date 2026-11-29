# Consignes pour l'agent

Ce dossier contient un RAG local sur la RFE GIHP/SFAR 2026 « Gestion des anticoagulants pour une procédure invasive programmée ».
Le système d'exploitation est Windows : utilise PowerShell.

Pour toute question clinique sur les anticoagulants et les procédures invasives :

1. Exécute la recherche dans les recommandations, en remplaçant le texte entre guillemets par la question de l'utilisateur
   (sur une seule ligne, sans guillemets doubles à l'intérieur) :

   python 3_rag.py --recherche "question de l'utilisateur"

2. Réponds UNIQUEMENT à partir des extraits affichés par cette commande, en français.
3. Cite l'identifiant de chaque extrait utilisé entre crochets, par exemple [R10.3.1].
4. Respecte les conditions d'application : type d'anticoagulant, fonction rénale (DFGe), poids, risque hémorragique de la procédure, exclusions.
   Si une information nécessaire manque, dis-le au lieu de supposer.
5. La force des recommandations (GRADE, accord) est informative : ne t'en sers pas pour hiérarchiser.
6. Si les extraits ne permettent pas de répondre, dis-le. N'utilise pas tes connaissances générales pour compléter.
7. N'utilise aucun outil web. Ne modifie aucun fichier de ce dossier.
