import java.util.*;

public class MinHashing {

    // Generate hash functions of form: h(x) = (a*x + b) % n
    static List<int[]> generateHashFunctions(int numHashes, int maxShingle) {
        Random rand = new Random();
        List<int[]> hashFunctions = new ArrayList<>();

        for (int i = 0; i < numHashes; i++) {
            int a = rand.nextInt(maxShingle - 1) + 1;
            int b = rand.nextInt(maxShingle - 1) + 1;
            hashFunctions.add(new int[]{a, b});
        }

        return hashFunctions;
    }

    // Compute MinHash signature matrix
    static int[][] computeSignatureMatrix(List<Set<Integer>> docs, int numHashes, int maxShingle) {

        int numDocs = docs.size();
        int[][] signatureMatrix = new int[numHashes][numDocs];

        // Initialize with large values
        for (int i = 0; i < numHashes; i++) {
            Arrays.fill(signatureMatrix[i], Integer.MAX_VALUE);
        }

        // Generate hash functions
        List<int[]> hashFunctions = generateHashFunctions(numHashes, maxShingle);

        // For each shingle ID
        for (int shingle = 0; shingle < maxShingle; shingle++) {

            // Apply all hash functions
            int[] hashValues = new int[numHashes];

            for (int h = 0; h < numHashes; h++) {
                int a = hashFunctions.get(h)[0];
                int b = hashFunctions.get(h)[1];

                hashValues[h] = (a * shingle + b) % maxShingle;
            }

            // For each document
            for (int d = 0; d < numDocs; d++) {
                if (docs.get(d).contains(shingle)) {

                    // Update signature values
                    for (int h = 0; h < numHashes; h++) {
                        signatureMatrix[h][d] =
                                Math.min(signatureMatrix[h][d], hashValues[h]);
                    }
                }
            }
        }

        return signatureMatrix;
    }

    // Compute similarity between two documents using MinHash signatures
    static double minHashSimilarity(int[] sig1, int[] sig2) {
        int equal = 0;

        for (int i = 0; i < sig1.length; i++) {
            if (sig1[i] == sig2[i])
                equal++;
        }
        return (double) equal / sig1.length;
    }

    // Main
    public static void main(String[] args) {

        // Example documents (as sets of integers / shingles)
        List<Set<Integer>> documents = new ArrayList<>();

        documents.add(new HashSet<>(Arrays.asList(1, 3, 4, 7, 8)));     // Doc 1
        documents.add(new HashSet<>(Arrays.asList(2, 3, 6, 7)));        // Doc 2
        documents.add(new HashSet<>(Arrays.asList(1, 4, 7, 9, 10)));    // Doc 3

        int numHashes = 6;       // Number of MinHash functions
        int maxShingle = 20;     // Max possible shingle ID

        int[][] signatureMatrix = computeSignatureMatrix(documents, numHashes, maxShingle);

        // Print Signature Matrix
        System.out.println("\nSignature Matrix:");
        for (int i = 0; i < numHashes; i++) {
            System.out.println(Arrays.toString(signatureMatrix[i]));
        }

        // Similarity between doc1 & doc2
        double sim12 = minHashSimilarity(
                getColumn(signatureMatrix, 0),
                getColumn(signatureMatrix, 1)
        );

        // Similarity between doc1 & doc3
        double sim13 = minHashSimilarity(
                getColumn(signatureMatrix, 0),
                getColumn(signatureMatrix, 2)
        );

        System.out.println("\nEstimated Similarity:");
        System.out.println("Doc1 vs Doc2 = " + sim12);
        System.out.println("Doc1 vs Doc3 = " + sim13);
    }

    // Helper: extract a column from matrix
    public static int[] getColumn(int[][] matrix, int col) {
        int[] result = new int[matrix.length];
        for (int i = 0; i < matrix.length; i++)
            result[i] = matrix[i][col];
        return result;
    }
}
