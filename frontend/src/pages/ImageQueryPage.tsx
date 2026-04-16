import { useState } from 'react'
import {
  Box,
  Button,
  FormControl,
  FormLabel,
  VStack,
  Text,
  Table,
  Thead,
  Tbody,
  Tr,
  Th,
  Td,
  useToast,
  Image,
} from '@chakra-ui/react'
import axios from 'axios'

const API_BASE_URL = 'http://localhost:5000'

// Matches API response from POST /ocr-query (same product shape as /product-recommendation)
interface Product {
  id: string
  name: string
  description: string
  price: number
  category: string
  score?: number
}

const ImageQueryPage = () => {
  const [selectedImage, setSelectedImage] = useState<File | null>(null)
  const [imagePreview, setImagePreview] = useState<string>('')
  const [loading, setLoading] = useState(false)
  const [response, setResponse] = useState<string>('')
  const [extractedText, setExtractedText] = useState<string>('')
  const [products, setProducts] = useState<Product[]>([])
  const toast = useToast()

  const handleImageChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0]
      setSelectedImage(file)
      setImagePreview(URL.createObjectURL(file))
    }
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!selectedImage) {
      toast({ title: 'Please select an image first.', status: 'error', duration: 5000, isClosable: true })
      return
    }
    setLoading(true)
    setResponse('')
    setExtractedText('')
    setProducts([])

    try {
      const formData = new FormData()
      formData.append('image_data', selectedImage)
      const result = await axios.post(`${API_BASE_URL}/ocr-query`, formData)
      setResponse(result.data.response ?? '')
      setExtractedText(result.data.extracted_text ?? '')
      setProducts(Array.isArray(result.data.products) ? result.data.products : [])
      if (result.data.extracted_text && !result.data.products?.length && result.data.response) {
        toast({ title: 'No products found', description: result.data.response, status: 'info', duration: 4000, isClosable: true })
      }
    } catch (err: unknown) {
      const msg = axios.isAxiosError(err) && err.response?.data?.response
        ? err.response.data.response
        : 'Failed to process the image. Is the backend running and is Tesseract OCR installed?'
      toast({ title: 'Error', description: msg, status: 'error', duration: 6000, isClosable: true })
      if (axios.isAxiosError(err) && err.response?.data?.extracted_text !== undefined) {
        setExtractedText(err.response.data.extracted_text ?? '')
      }
    } finally {
      setLoading(false)
    }
  }

  return (
    <VStack spacing={8} align="stretch">
      <Box bg="white" p={6} rounded="lg" shadow="sm">
        <form onSubmit={handleSubmit}>
          <FormControl>
            <FormLabel>Upload an image with your handwritten query</FormLabel>
            <input
              type="file"
              accept="image/*"
              onChange={handleImageChange}
              style={{ display: 'none' }}
              id="image-upload"
            />
            <Button
              as="label"
              htmlFor="image-upload"
              colorScheme="gray"
              width="full"
              cursor="pointer"
              mb={4}
            >
              Choose Image
            </Button>
          </FormControl>

          {imagePreview && (
            <Box mt={4} maxW="300px" mx="auto">
              <Image src={imagePreview} alt="Preview" rounded="md" />
            </Box>
          )}

          <Button
            mt={4}
            colorScheme="blue"
            type="submit"
            isLoading={loading}
            loadingText="Processing..."
            width="full"
            isDisabled={!selectedImage}
          >
            Process Image
          </Button>
        </form>
      </Box>

      {extractedText && (
        <Box bg="white" p={6} rounded="lg" shadow="sm">
          <Text fontWeight="semibold" mb={2}>Extracted text</Text>
          <Text fontSize="md" color="gray.700">{extractedText || '(none)'}</Text>
        </Box>
      )}

      {response && (
        <Box bg="white" p={6} rounded="lg" shadow="sm">
          <Text fontWeight="semibold" mb={2}>Response</Text>
          <Text fontSize="lg">{response}</Text>
        </Box>
      )}

      {products.length > 0 && (
        <Box bg="white" p={6} rounded="lg" shadow="sm" overflowX="auto">
          <Table variant="simple">
            <Thead>
              <Tr>
                <Th>Stock Code</Th>
                <Th>Product</Th>
                <Th isNumeric>Price</Th>
                <Th>Category</Th>
              </Tr>
            </Thead>
            <Tbody>
              {products.map((product) => (
                <Tr key={product.id}>
                  <Td>{product.id}</Td>
                  <Td>{product.name || product.description}</Td>
                  <Td isNumeric>${Number(product.price).toFixed(2)}</Td>
                  <Td>{product.category}</Td>
                </Tr>
              ))}
            </Tbody>
          </Table>
        </Box>
      )}
      {!loading && extractedText && response && products.length === 0 && (
        <Box bg="white" p={6} rounded="lg" shadow="sm">
          <Text color="gray.600">No products to display for the extracted text.</Text>
        </Box>
      )}
    </VStack>
  )
}

export default ImageQueryPage 