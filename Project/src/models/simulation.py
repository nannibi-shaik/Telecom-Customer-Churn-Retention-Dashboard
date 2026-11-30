"""Transparent assumption-based retention offer scenarios (not causal model estimates)."""
REDUCTIONS={'Discount 10%':0.10,'Discount 20%':0.18,'Free Upgrade':0.15,'Loyalty Bonus':0.12,'Contract Extension (1yr)':0.20,'Contract Extension (2yr)':0.25,'Bundle Services':0.17}
OFFERS=list(REDUCTIONS)
def simulate_retention_offer(base_prob,offer_type,tenure,monthly_charges):
    # These are illustrative assumptions only; no offer-effect data was used to train the model.
    reduction=REDUCTIONS.get(offer_type,0)
    tenure_factor=min(max(tenure,0)/24,1)*0.02
    charge_factor=min(max(monthly_charges,0)/120,1)*0.01
    return float(max(0.01,min(1.0,base_prob*(1-reduction-tenure_factor-charge_factor))))
def get_risk_factors(customer_data):
    f=[]
    if customer_data.get('contract')=='Month-to-month': f.append('Month-to-month contract (rule-based indicator)')
    if customer_data.get('tenure',0)<12: f.append('Low tenure (<12 months; rule-based indicator)')
    if customer_data.get('monthly_charges',0)>80: f.append('Higher monthly charges (above $80; rule-based indicator)')
    if customer_data.get('internet_service')=='Fiber optic': f.append('Fiber optic service (rule-based indicator)')
    if customer_data.get('payment_method')=='Electronic check': f.append('Electronic check payment (rule-based indicator)')
    if customer_data.get('tech_support')=='No': f.append('No tech support (rule-based indicator)')
    if customer_data.get('senior_citizen')==1: f.append('Senior citizen (rule-based indicator)')
    return f
