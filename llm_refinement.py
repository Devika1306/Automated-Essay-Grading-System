def refine_score(predicted_score, similarity_score, sentiment, features):

    refined_score = predicted_score

    # Similarity improvement
    if similarity_score > 80:
        refined_score += 0.5

    elif similarity_score > 60:
        refined_score += 0.3

    # Positive sentiment bonus
    if sentiment == "Positive":
        refined_score += 0.2

    # Feature engineering improvements
    if features["word_count"] > 200:
        refined_score += 0.2

    if features["unique_words"] > 100:
        refined_score += 0.2

    # Maximum limit
    if refined_score > 5:
        refined_score = 5

    refined_score = round(refined_score, 2)

    # AI-style feedback
    if refined_score >= 4:

        ai_feedback = (
            "The essay demonstrates strong coherence, "
            "good vocabulary richness, and effective explanation."
        )

    elif refined_score >= 3:

        ai_feedback = (
            "The essay is fairly organized and relevant, "
            "but could benefit from stronger supporting arguments."
        )

    else:

        ai_feedback = (
            "The essay requires improvement in clarity, "
            "content depth, and organization."
        )

    return refined_score, ai_feedback