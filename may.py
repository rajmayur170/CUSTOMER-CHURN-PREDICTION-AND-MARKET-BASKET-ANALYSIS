
import streamlit as st
import pandas as pd
import joblib
import re
import ast

# ---------------------- LOAD MODEL ----------------------

model = joblib.load("decision_tree_model.pkl")

st.title("Customer Churn Prediction and Market Basket Analysis")

menu = st.sidebar.selectbox(
    "Select Module",
    ["Churn Prediction", "Market Basket Analysis"]
)


# ---------------------- CHURN PREDICTION ----------------------

if menu == "Churn Prediction":

    st.header("Customer Churn Prediction")

    age = st.number_input(
        "Customer Age",
        min_value=18,
        max_value=100,
        value=30
    )

    # Product Category Mapping

    product_map = {
        "Beauty": 0,
        "Clothing": 1,
        "Electronics": 2,
        "Home": 3
    }

    product = st.selectbox(
        "Product Category",
        [
            "Beauty",
            "Clothing",
            "Electronics",
            "Home"
        ]
    )

    price = st.number_input(
        "Product Price",
        min_value=0.0,
        max_value=100000.0,
        value=1000.0
    )

    quantity = st.number_input(
        "Quantity",
        min_value=1,
        max_value=20,
        value=1
    )

    if st.button("Predict"):

        total_bill = price * quantity

        # Product Category Encoding

        product_encoded = product_map[product]

        # Prepare Input Data

        data = pd.DataFrame([{
            "Customer Age": age,
            "Product Category": product_encoded,
            "Product Price": price,
            "Quantity": quantity,
            "Total Purchase Amount": total_bill
        }])

        # Check Model Features

        if not hasattr(model, "feature_names_in_"):

            st.error("Model feature names are not available.")

        else:

            model_features = list(model.feature_names_in_)

            # One-Hot Encoding Support

            possible_cols = [
                f"Product Category_{product}",
                f"Product_{product}",
                product
            ]

            for p_col in possible_cols:

                if p_col in model_features:
                    data[p_col] = 1

            # Add Missing Features

            for col in model_features:

                if col not in data.columns:
                    data[col] = 0

            # Arrange Columns

            data = data[model_features]

            # Prediction

            prediction = model.predict(data)[0]

            # ---------------- RESULT ----------------

            st.subheader("Prediction Result")

            st.write("Product Category :", product)
            st.write("Product Price :", price)
            st.write("Quantity :", quantity)
            st.write("Total Purchase Amount :", total_bill)

            # Check Actual Prediction Value

            if prediction == 1:

                st.error("Customer is likely to Churn.")

            elif prediction == 0:

                st.success("Customer is not likely to Churn.")

            else:

                st.warning("Unknown Prediction Value: " + str(prediction))


# ---------------------- MARKET BASKET ANALYSIS ----------------------

elif menu == "Market Basket Analysis":

    st.header("Market Basket Analysis")

    try:

        rules = pd.read_csv("apriori_rules.csv")

        # Clean frozenset Format

        def clean_items(value):

            try:

                items = ast.literal_eval(str(value))

                if isinstance(items, (set, frozenset, list, tuple)):

                    return ", ".join(
                        sorted(map(str, items))
                    )

                return str(items)

            except:

                value = str(value)

                value = re.sub(
                    r"frozenset\(\{|\{|\}\)|\}",
                    "",
                    value
                )

                value = value.replace("'", "")
                value = value.replace('"', "")

                return ", ".join(
                    sorted(
                        item.strip()
                        for item in value.split(",")
                        if item.strip()
                    )
                )

        for col in ["antecedents", "consequents"]:

            rules[col] = rules[col].apply(clean_items)

        # Select Product

        product = st.selectbox(
            "Select Product",
            sorted(rules["antecedents"].dropna().unique())
        )

        if st.button("Recommend"):

            result = rules[
                rules["antecedents"] == product
            ]

            if not result.empty:

                best = result.sort_values(
                    by="confidence",
                    ascending=False
                ).iloc[0]

                st.success(
                    f"If customer buys {best['antecedents']}, "
                    f"recommend {best['consequents']}."
                )

                st.write(
                    "Confidence :",
                    round(best["confidence"], 2)
                )

                st.write(
                    "Support :",
                    round(best["support"], 2)
                )

                st.write(
                    "Lift :",
                    round(best["lift"], 2)
                )

            else:

                st.warning("No recommendation found.")

        # Association Rules

        st.subheader("Association Rules")

        st.dataframe(rules)

    except FileNotFoundError:

        st.error("apriori_rules.csv file not found.")
