import streamlit as st
import pandas as pd
import numpy as np
import joblib


def cyclic_hour(X):
    X = X.copy()
    X['hour_sin'] = np.sin(2 * np.pi * X['Hour'] / 24)
    X['hour_cos'] = np.cos(2 * np.pi * X['Hour'] / 24)
    return X[['hour_sin', 'hour_cos']]

def cyclic_month(X):
    X = X.copy()
    X['month_sin'] = np.sin(2 * np.pi * X['Month'] / 12)
    X['month_cos'] = np.cos(2 * np.pi * X['Month'] / 12)
    return X[['month_sin', 'month_cos']]


model = joblib.load("finale.pkl")

st.set_page_config(page_title="Ride Cancellation Risk Predictor", layout="centered")

st.title("🚕 Ride Cancellation Risk Prediction")
st.write("Predict the probability of ride cancellation before completion.")


pickup_locations = [
    "Palam Vihar", "Shastri Nagar", "Khandsa", "Central Secretariat", "Ghitorni Village", "AIIMS", "Vaishali", "Mayur Vihar", "Noida Sector 62", "Rohini", "Udyog Bhawan", "Vidhan Sabha", "Patel Chowk", "Malviya Nagar", "Madipur", "Jama Masjid", "IGI Airport", "Vinobapuri", "Kashmere Gate", "Pitampura", "Punjabi Bagh", "Greater Noida", "Tis Hazari", "Noida Sector 18", "Kanhaiya Nagar", "Okhla", "Cyber Hub", "Sadar Bazar Gurgaon", "Shastri Park", "Faridabad Sector 15", "Qutub Minar", "Mundka", "DLF City Court", "New Colony", "Nirman Vihar", "New Delhi Railway Station", "Civil Lines Gurgaon", "Seelampur", "Noida Extension", "Adarsh Nagar", "Panipat", "Karol Bagh", "Sultanpur", "Moti Nagar", "Dilshad Garden", "Aya Nagar", "Rajiv Chowk", "MG Road", "Jasola", "Ardee City", "Meerut", "Anand Vihar ISBT", "Lajpat Nagar", "Tughlakabad", "Karkarduma", "Dwarka Mor", "Anand Vihar", "Uttam Nagar", "Model Town", "Mandi House", "Ghitorni", "Rajiv Nagar", "Sohna Road", "Bahadurgarh", "Moolchand", "INA Market", "Sushant Lok", "IIT Delhi", "Satguru Ram Singh Marg", "Munirka", "IGNOU Road", "Akshardham", "Chhatarpur", "IMT Manesar", "Azadpur", "Jhilmil", "Sikanderpur", "Rohini West", "Kashmere Gate ISBT", "Kherki Daula Toll", "IFFCO Chowk", "Hauz Rani", "Sarai Kale Khan", "Vishwavidyalaya", "Maidan Garhi", "Yamuna Bank", "Khan Market", "Pragati Maidan", "Mansarovar Park", "Rithala", "Saidulajab", "Nawada", "Shahdara", "Tilak Nagar", "DLF Phase 3", "Laxmi Nagar", "Huda City Centre", "Mehrauli", "Botanical Garden", "Ramesh Nagar", "Dwarka Sector 21", "Noida Film City", "India Gate", "Barakhamba Road", "Gurgaon Sector 56", "Ashram", "Gurgaon Sector 29", "Jor Bagh", "Saket", "Basai Dhankot", "Udyog Vihar Phase 4", "Raj Nagar Extension", "Lok Kalyan Marg", "Greater Kailash", "Sarojini Nagar", "GTB Nagar", "Vatika Chowk", "Golf Course Road", "Ghaziabad", "Narsinghpur", "Panchsheel Park", "Badarpur", "Pataudi Chowk", "Gwal Pahari", "Tagore Garden", "Samaypur Badli", "Hero Honda Chowk", "Delhi Gate", "Chanakyapuri", "RK Puram", "Shivaji Park", "Keshav Puram", "Saket A Block", "ITO", "Indraprastha", "Janakpuri", "Ashok Park Main", "Connaught Place", "Jahangirpuri", "Govindpuri", "Welcome", "Preet Vihar", "Indirapuram", "Kalkaji", "Sonipat", "Netaji Subhash Place", "South Extension", "Kadarpur", "Arjangarh", "Chirag Delhi", "Manesar", "Green Park", "Badshahpur", "Ashok Vihar", "Nehru Place", "Chandni Chowk", "Gurgaon Railway Station", "Inderlok", "Rajouri Garden", "Bhiwadi", "Subhash Chowk", "Rohini East", "Peeragarhi", "Vasant Kunj", "Pulbangash", "Kaushambi", "Bhikaji Cama Place", "Kirti Nagar", "Paharganj", "Subhash Nagar", "Old Gurgaon", "Udyog Vihar", "Hauz Khas", "Paschim Vihar", "Ambience Mall", "Lal Quila"
]

payment_methods = ['UPI', 'Wallet', 'Debit Card', 'Credit Card', 'Cash']
vehicle_types = ['eBike','Go Sedan','Auto','Premier Sedan','Bike','Go Mini','Uber XL']

pickup = st.selectbox("Pickup Location", pickup_locations)
drop = st.selectbox("Drop Location", pickup_locations)

col1, col2 = st.columns(2)
with col1:
    avg_vtat = st.number_input("Avg VTAT", min_value=0.0, step=0.1)
    booking_value = st.number_input("Booking Value", min_value=0.0, step=10.0)
    hour = st.slider("Hour of Day", 0, 23, 12)

with col2:
    avg_ctat = st.number_input("Avg CTAT", min_value=0.0, step=0.1)
    ride_distance = st.number_input("Ride Distance (km)", min_value=0.0, step=0.1)
    month = st.slider("Month", 1, 12, 6)

payment = st.selectbox("Payment Method", payment_methods)
vehicle = st.selectbox("Vehicle Type", vehicle_types)


if st.button("Predict Cancellation Risk"):
    input_df = pd.DataFrame([{
        'Pickup Location': pickup,
        'Drop Location': drop,
        'Avg VTAT': avg_vtat,
        'Avg CTAT': avg_ctat,
        'Booking Value': booking_value,
        'Ride Distance': ride_distance,
        'Hour': hour,
        'Month': month,
        'Payment Method': payment,
        'Vehicle Type': vehicle
    }])

    prob_complete = model.predict_proba(input_df)[0][1]
    prob_cancel = 1 - prob_complete

    st.subheader("📊 Prediction Result")
    st.metric(
        label="Cancellation Risk Probability",
        value=f"{prob_cancel:.2%}"
    )

    if prob_cancel >= 0.5:
        st.error("⚠️ High Risk of Cancellation")
    else:
        st.success("✅ Low Risk of Cancellation")
