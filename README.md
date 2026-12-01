# TP_Systeme-multi-agent

## Executar

```bash
python main.py
python -m unittest discover -s tests
```

## Etapas do modelo

A negociação bilateral alterna propostas e respostas. Quando uma proposta é
aceita, esse é o preço final. Os agentes também validam preços, limites e
parâmetros de negociação.

**Formação de grupos:** `build_buyer_pair_values` calcula a economia de cada par
de compradores com um desconto configurável (5% por padrão), limitado pelo
preço mínimo do vendedor. Um par só recebe valor positivo se todos aceitarem o
serviço e puderem pagar o preço com desconto. `GreedyCouplage` recebe os valores
agregados, escolhe primeiro o par de maior valor positivo e não reutiliza
agentes. Agentes sem par ficam sozinhos, com valor zero. É uma heurística
gulosa: não garante o acoplamento de valor global máximo.

**Negociação e análise:** `run_group_comparison` recebe as coalizões formadas e
executa negociações bilaterais para compradores individuais e uma negociação
por grupo. Compara taxa de conclusão, quantidade de contratos, preço médio por
bilhete, custo total e ganho do vendedor. Os cenários variam configurações da
estratégia Zeuthen (passo de preço, limite de concessão e quantidade máxima de
propostas) e o desconto de 0%, 5% e 10%.

**Protocolos:** `Interaction` implementa concessão monotônica com estratégia
Zeuthen. `RubinsteinInteraction` calcula o acordo de equilíbrio com o comprador
como primeiro proponente e fatores de desconto informados. `ContractNetInteraction`
faz chamada de propostas, coleta lances de preço fixo e atribui o contrato ao
menor lance elegível (preferência do comprador desempata). O exemplo principal
compara preço e ganhos de comprador/vendedor nesses três protocolos.

O desconto nunca reduz o preço abaixo do mínimo do vendedor. O modelo assume
que há bilhetes suficientes e aplica o mesmo preço unitário a todos os membros
do par; ainda não considera outros fatores de perfil ou histórico nas
coalizões. “Negociação multi-fases” ainda precisa da definição usada na aula
(quais são as fases e suas regras) para não adotar uma interpretação arbitrária.

Esta é uma aproximação gulosa centralizada sobre valores agregados; não modela
um protocolo descentralizado de acoplamento sem partilha de informação entre
agentes.