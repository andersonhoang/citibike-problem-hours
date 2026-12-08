import re, json, sys
src = open('deck_template.html', encoding='utf-8').read()
# keep script headers in step with targets
data = open('chartdata.json', encoding='utf-8').read()
src = src.replace('__DATA__', data)
learn = src.replace('__MODE__', 'learn').replace('__TITLE__', 'LEARNING DECK · Citi Bike problem hours')
pres = src.replace('__MODE__', 'present').replace('__TITLE__', 'Predicting Citi Bike problem hours three hours ahead')
pres = re.sub(r'<section class="slide learn-only".*?</section>\s*', '', pres, flags=re.S)
pres = re.sub(r'<aside class="notes">.*?</aside>', '', pres, flags=re.S)
open('CitiBike_LearningDeck.html', 'w', encoding='utf-8').write(learn)
open('CitiBike_PresentationDeck.html', 'w', encoding='utf-8').write(pres)
print(len(learn), len(pres), pres.count('class="slide'), learn.count('class="slide'))
