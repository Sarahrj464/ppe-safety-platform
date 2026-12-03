from app.tracker import PersonTracker

tr = PersonTracker()
print(tr.update([[100, 100, 200, 300]], 0.0))   # naya insaan
print(tr.update([[110, 100, 210, 300]], 0.2))   # thoda hila, wohi insaan
print(tr.update([[600, 100, 700, 300]], 0.4))   # door, naya insaan