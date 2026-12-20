from freeze import *
from collections import Counter
T=D/'MANUSCRIPT_SUMMARY_TABLES';U=D/'FIGURE_SOURCE_TABLES'
for p in [T,U]:p.mkdir(exist_ok=True)
def readcsv(p):return list(csv.DictReader(open(p)))
def rows(n):return readcsv(D/(n+'.csv'))
def write(p,header,data):
 with open(str(p)+'.csv','w') as f:
  w=csv.writer(f);w.writerow(header.split());w.writerows(data)
def note(n,s): (D/(n+'.md')).write_text(s.strip()+'\n')
def tables():
 write(T/'population','category patients reference_paths cells',[(r['value'],sum(int(a['case_n']) for a in rows('welch_all_9600') if a['canonical_race']==r['value'] and a['feature']=='chin_height'),{'African':52,'Asian':190,'European':647}[r['value']],int(r['planned'])//120) for r in rows('welch_retention_by_stratum') if r['stratum']=='canonical_race'])
 write(T/'discoveries','analysis unit planned BH BY',[['MW','syndrome/category/feature',9600,982,249],['VE','syndrome/feature',8040,960,299],['mean square','syndrome/region',469,234,118],['Welch','syndrome/category/feature',9600,1444,354],['interaction','syndrome/pair/feature',1920,68,41],['detailed KW','feature',120,114,111]])
 write(U/'overlap','comparison unit left_only both right_only',[['MW vs VE','syndrome/feature',79,812,148],['MW vs Welch','syndrome/category/feature',203,779,665],['broad vs detailed','reference feature',0,104,10]])
 for folder in [T,U]:
  write(folder/'annotation','scope unit reviewed concordant potential_mismatch indirect no_catalog_match uncertain directional_n',[['MW','category-specific',982,109,22,178,329,344,131],['VE only multi','pair',95,0,0,35,0,60,0],['VE only single','pair',53,5,4,11,15,18,9],['group only','region',17,0,0,3,0,14,0]])
  write(folder/'sensitivity','endpoint numerator denominator unit',[['stable incl fixed references',849,982,'MW discoveries'],['stable varying references',269,387,'MW discoveries'],['Welch retained',779,982,'MW discoveries'],['sex VE retained',89,95,'multi-group additions'],['sex regional retained',228,234,'regions'],['highlight removed',6,6,'selected regions'],['related removed',4,5,'supported selected regions'],['any discovery random pitch',7,1000,'placebo replicates'],['any discovery imbalanced pitch',229,1000,'placebo replicates'],['within category BH',103,9600,'keys'],['within category sex age BH',92,9600,'keys'],['upper MC BH per design',0,9600,'keys']])
 write(U/'welch','category MW retained',[(r['value'],r['mw'],r['both']) for r in rows('welch_retention_by_stratum') if r['stratum']=='canonical_race'])
 cols='disease canonical_race feature case_n reference_n hedges_g mw_q mw_by welch_bh VE_q_bh VE_sex_q_bh region_primary_q_bh within_race_q_global_BH_empirical MW_class_id VE_only_class_id selected_global_significance_retained_x_n regional_only_lead'
 write(T/'case_studies',cols,[[r[k] for k in cols.split()] for r in rows('candidate_detail')])
 write(T/'directional_coverage','set class_id BY_MW BY_VE records',[( *k,n) for k,n in Counter((r['set'],r['class_id'],float(r['mw_by'])<.05 if r['mw_by'] else 'NA',float(r['ve_by'])<.05) for r in rows('feature_annotation_consolidated')).items()])
note('annotation_results','''# Clinical correspondence
The 982 primary category-specific rows represent 891 distinct syndrome–feature pairs. Their union with 960 van Elteren pairs contains 1,039 pairs. The audit keeps all primary rows plus 148 additional pairs, so 1,130 records cover the union. Shared pairs retain the category-specific review. No pooled direction was inferred from them.

The five codes denote directional support (1), possible relative mismatch (2), broader or indirect evidence (3), no corresponding match in scope (4), and uncertain (5). See annotation_mapping_crosswalk.csv for subreasons. On the primary screen, 109 of 131 directionally interpretable records agreed, including 102/123 on shared pairs and 7/8 on MW-only pairs. Twenty-two possible mismatches require construct review. Of the remaining 851, 178 had nondirectional related evidence, 329 had no mapped catalog match and 344 were uncertain.

Among 95 additional multi-category pairs, 31 had indirect evidence, four extended a known trait and 60 remained uncertain. Of 53 single-category additions, five of nine directional comparisons agreed with rank direction. Four were potentially discordant, 11 indirect, 15 unmatched and 18 uncertain. No single-category addition reflects pooling. For 17 grouped-only regions, we reviewed the largest squared-Z contributor descriptively. Three had related terms and 14 remained uncertain. No regional test establishes an individual measure or its direction.

The registry links exact disease and trait mappings to frozen HPO (ontology 2026-09-01, annotations 2026-09-02), Orphadata (2026-06-23) and previously reviewed narrative sources. Join by disease and feature, plus category for MW. Negated terms are excluded from positive support. Prior access notes are preserved. No fresh full-text review or external clinical validation was conducted. Mapping confidence is qualitative and depends on diagnosis scope and construct comparability. A catalog gap cannot establish novelty. Category labels have no corresponding category-specific clinical adjudication.''')
if __name__=='__main__':tables()
