"""
generate_sample_data.py
-----------------------
Generates a sample Indian news dataset CSV for testing the fake news detector.
Run this if you don't have a real dataset yet.

Usage: python generate_sample_data.py
Output: data/indian_news.csv  (200 sample rows)
"""

import os
import random
import pandas as pd

random.seed(42)

REAL_NEWS = [
    ("PM Modi inaugurates new metro line in Ahmedabad",
     "Prime Minister Narendra Modi inaugurated the new metro rail line connecting Ahmedabad to Gandhinagar. The project, costing Rs 1,500 crore, will benefit over two lakh commuters daily and significantly reduce traffic on the highway."),
    ("India's GDP grows at 6.5% in Q3",
     "India's Gross Domestic Product expanded at 6.5 percent in the third quarter of the fiscal year, according to data released by the Ministry of Statistics and Programme Implementation. Growth was driven by manufacturing and services."),
    ("Supreme Court upholds farm laws repeal",
     "The Supreme Court of India on Monday upheld the government's decision to repeal the three controversial farm laws, noting that the legislative process was followed correctly. Farmer unions welcomed the verdict."),
    ("ISRO successfully launches PSLV-C56 mission",
     "The Indian Space Research Organisation successfully launched the PSLV-C56 mission from Sriharikota, placing seven satellites into orbit. The mission marks another milestone for India's commercial space programme."),
    ("Monsoon arrives early in Kerala",
     "The India Meteorological Department confirmed that the southwest monsoon arrived in Kerala two days ahead of its normal schedule. Heavy rainfall is expected across coastal areas of Kerala and Karnataka in the coming week."),
    ("RBI keeps repo rate unchanged at 6.5%",
     "The Reserve Bank of India's Monetary Policy Committee voted to keep the benchmark repo rate unchanged at 6.5 percent, citing the need to monitor inflation trends before considering any adjustments."),
    ("India wins cricket series against Australia",
     "India defeated Australia by 44 runs in the final match of the three-match ODI series, clinching the series 2-1. Virat Kohli scored a century while Jasprit Bumrah took four wickets."),
    ("New education policy implemented in Maharashtra",
     "Maharashtra became the latest state to implement the National Education Policy 2020, introducing vocational training from Class 6 and mother tongue instruction in primary schools across government-run institutions."),
    ("Delhi Metro extends Green Line to Bahadurgarh",
     "The Delhi Metro Rail Corporation inaugurated the extension of the Green Line to Bahadurgarh in Haryana, adding five new stations and bringing the total metro network length to over 390 kilometres."),
    ("India-Bangladesh sign river water treaty",
     "India and Bangladesh signed a landmark agreement on sharing river water from the Teesta river, resolving a long-standing dispute between the two neighbours. The treaty was hailed by officials from both sides."),
    ("Sensex crosses 75,000 mark for first time",
     "The Bombay Stock Exchange's benchmark Sensex crossed the 75,000 mark for the first time in history on Thursday, driven by foreign institutional buying and strong quarterly results from major IT companies."),
    ("Tamil Nadu launches free laptop scheme for students",
     "The Tamil Nadu government launched its free laptop scheme for Class 11 students, distributing 2.4 lakh laptops at a ceremony in Chennai. Chief Minister M.K. Stalin said education technology would transform learning outcomes."),
    ("Chandrayaan-3 finds water ice near lunar south pole",
     "Scientists analysing data from the Chandrayaan-3 mission confirmed the presence of water ice deposits near the lunar south pole, a significant finding that could support future manned missions to the Moon."),
    ("India overtakes Japan to become third largest economy",
     "India surpassed Japan to become the world's third-largest economy in terms of purchasing power parity, according to the latest World Bank report. India's economy has grown rapidly over the past decade."),
    ("Uttarakhand builds new road connectivity to border villages",
     "The Border Roads Organisation completed construction of all-weather road connectivity to 15 previously isolated villages in Uttarakhand near the Line of Actual Control, improving both civilian and strategic access."),
]

FAKE_NEWS = [
    ("BREAKING: 5G towers secretly inject microchips, government hiding truth",
     "Reliable sources have confirmed that 5G mobile towers being installed across Indian cities are secretly injecting nano-microchips into citizens through electromagnetic waves. The government is suppressing this information to protect corporate interests. Share before it is deleted!"),
    ("Cow urine cures cancer completely in 3 days, doctors silenced",
     "A major scientific discovery suppressed by the pharmaceutical industry reveals that drinking purified cow urine mixed with turmeric can completely eliminate all types of cancer within 72 hours. Doctors who shared this information have been silenced."),
    ("WhatsApp to start charging Rs 500 per month from next week",
     "WhatsApp has officially announced that it will begin charging Indian users Rs 500 per month starting from Monday. Users who do not pay will lose access to all their chats and contacts. Share this message to warn your family and friends immediately."),
    ("Government secretly plans to ban cash withdrawals above Rs 100",
     "According to a leaked Finance Ministry document, the government is planning to restrict cash withdrawals to Rs 100 per day as part of a secret digital India initiative. Banks have been instructed to begin implementation from next month."),
    ("NASA confirms Earth will experience 15 days of darkness next month",
     "NASA has officially confirmed that Earth will experience 15 consecutive days of complete darkness next month due to an alignment of planets. Citizens are advised to stock food and candles. The government has issued a secret advisory to military units."),
    ("Indian politician caught eating beef at five-star hotel, video viral",
     "A video going viral on WhatsApp allegedly shows a prominent BJP politician consuming beef at a five-star hotel in Delhi. The video has not been verified by any media outlet but has been viewed over 10 million times."),
    ("RBI to delete all bank accounts with zero balance on December 31",
     "The Reserve Bank of India has issued a secret circular instructing all banks to permanently delete accounts that have not been used in the past six months. Account holders with zero balance will lose all their details. Deposit at least Rs 1 to save your account."),
    ("Onion prices to rise to Rs 500 per kg due to secret export deal",
     "India has secretly signed an export deal with China to export all onion stocks, which will cause prices to skyrocket to Rs 500 per kg by next month. Hoarders are already buying in bulk. Stock up now before it's too late."),
    ("Corona vaccine contains live virus, turns recipients magnetic",
     "Doctors across India have confirmed that the COVID-19 vaccine distributed in rural areas contains a live virus that makes recipients' skin magnetic. Metal objects stick to the injection site. The government is aware but suppressing information."),
    ("Free LPG cylinders for all Indians starting January 1",
     "The government has announced a secret scheme to provide free LPG cylinders to every Indian household starting January 1. To register, send your Aadhaar number to this WhatsApp number within 24 hours and get five free cylinders immediately."),
    ("New SIM card regulation will disconnect all phones without re-registration",
     "TRAI has announced that all mobile SIM cards must be re-registered by visiting the nearest police station within 15 days or they will be permanently disconnected. Failure to comply may result in legal action. Share this urgent notice."),
    ("Ancient Hindu text predicts exact date of World War III in 2024",
     "A recently decoded verse from an ancient Hindu scripture accurately predicts World War III will begin on a specific date in 2024, when a planetary alignment triggers global conflict. Western scientists have secretly confirmed the translation."),
    ("Amul is shutting down due to foreign pressure from Nestle",
     "Reliable industry sources confirm that Amul is being forced to shut down its dairy operations due to heavy lobbying by foreign multinational Nestle and other companies. The government is considering selling Amul to private foreign investors."),
    ("Eating turmeric daily protects fully against all viral infections",
     "Research from an unnamed Indian institution has proven that consuming one tablespoon of raw turmeric daily provides 100 percent immunity against all viral infections including COVID, dengue, and influenza. Pharmaceutical companies are suppressing this cure."),
    ("Pakistan ISI agents arrested in Bengaluru with nuclear device blueprint",
     "Security forces arrested five Pakistani ISI agents in Bengaluru who were found carrying blueprints for a small nuclear device. The incident has been completely blacked out by mainstream media under government orders. Share to expose the truth."),
]

def generate_dataset(n_real: int = 100, n_fake: int = 100) -> pd.DataFrame:
    rows = []
    
    # Generate real news rows by sampling with variation
    for i in range(n_real):
        base = REAL_NEWS[i % len(REAL_NEWS)]
        rows.append({
            'title': base[0],
            'text': base[1] + f" (Report #{i+1})",
            'label': 'real'
        })
    
    # Generate fake news rows
    for i in range(n_fake):
        base = FAKE_NEWS[i % len(FAKE_NEWS)]
        rows.append({
            'title': base[0],
            'text': base[1] + f" (Report #{i+1})",
            'label': 'fake'
        })
    
    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # Shuffle
    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate_dataset(n_real=100, n_fake=100)
    output_path = "data/indian_news.csv"
    df.to_csv(output_path, index=False)
    print(f"[INFO] Sample dataset saved to: {output_path}")
    print(f"[INFO] Shape: {df.shape}")
    print(f"[INFO] Label counts:\n{df['label'].value_counts()}")
    print("\nFirst 3 rows:")
    print(df.head(3).to_string())
