# Known coupling: A-B substation pair

Substations A and B share two transmission feeders and are 8 km apart. When B's
load drops sharply, ~35% of the dropped load redistributes to A within 60 seconds.
If A's headroom is already < 8 MW, A will trip on under-frequency.

## Mitigation

Lower A's trigger BEFORE dropping B's. The 11:42 Tuesday incident on 14 Mar was
the canonical example — the operator's fix at the time was to set A=80 then B=86.
