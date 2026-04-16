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
  Badge,
} from '@chakra-ui/react'
import axios from 'axios'

const API_BASE_URL = 'http://localhost:5000'

interface Product {
  id: string
  name: string
  description: string
  price: number
  category: string
}

const ProductImagePage = () => {
  const [selectedImage, setSelectedImage] = useState<File | null>(null)
  const [imagePreview, setImagePreview] = useState<string>('')
  const [loading, setLoading] = useState(false)
  const [response, setResponse] = useState<string>('')
  const [products, setProducts] = useState<Product[]>([])
  const [detectedClass, setDetectedClass] = useState<string>('')
  const [confidence, setConfidence] = useState<number | null>(null)
  const [lookupStatus, setLookupStatus] = useState<'ok' | 'failed' | ''>('')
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
      toast({
        title: 'Error',
        description: 'Please select a product image first.',
        status: 'error',
        duration: 5000,
        isClosable: true,
      })
      return
    }

    setLoading(true)
    setResponse('')
    setProducts([])
    setDetectedClass('')
    setConfidence(null)
    setLookupStatus('')

    try {
      const formData = new FormData()
      formData.append('product_image', selectedImage)

      const result = await axios.post(`${API_BASE_URL}/image-product-search`, formData)
      setResponse(result.data.response ?? '')
      setProducts(Array.isArray(result.data.products) ? result.data.products : [])
      setDetectedClass(result.data.detected_class || '')
      setConfidence(typeof result.data.confidence === 'number' ? result.data.confidence : null)
      setLookupStatus(result.data.lookup_status === 'failed' ? 'failed' : 'ok')
      if (result.data.lookup_status === 'failed') {
        toast({
          title: 'Lookup fallback',
          description: 'Image classification worked, but related product lookup is unavailable right now.',
          status: 'warning',
          duration: 5000,
          isClosable: true,
        })
      }
    } catch (error: unknown) {
      const msg = axios.isAxiosError(error) && error.response?.data?.response
        ? error.response.data.response
        : 'Failed to process the product image. Please train the CNN model and restart backend.'
      toast({
        title: 'Error',
        description: msg,
        status: 'error',
        duration: 5000,
        isClosable: true,
      })
    } finally {
      setLoading(false)
    }
  }

  return (
    <VStack spacing={8} align="stretch">
      <Box bg="white" p={6} rounded="lg" shadow="sm">
        <form onSubmit={handleSubmit}>
          <FormControl>
            <FormLabel>Upload a product image to find similar items</FormLabel>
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
              Choose Product Image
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
            Find Similar Products
          </Button>
        </form>
      </Box>

      {detectedClass && (
        <Box bg="white" p={6} rounded="lg" shadow="sm">
          <Text fontSize="lg" mb={2}>
            Detected Product Category:
          </Text>
          <Badge colorScheme="blue" fontSize="md" px={3} py={1}>
            {detectedClass}
          </Badge>
          {confidence !== null && (
            <Text mt={3} color="gray.600">
              Confidence: {(confidence * 100).toFixed(2)}%
            </Text>
          )}
          {lookupStatus === 'failed' && (
            <Text mt={2} color="orange.500">
              Related product lookup is temporarily unavailable.
            </Text>
          )}
        </Box>
      )}

      {response && (
        <Box bg="white" p={6} rounded="lg" shadow="sm">
          <Text fontSize="lg" mb={4}>
            {response}
          </Text>
        </Box>
      )}

      {products.length > 0 && (
        <Box bg="white" p={6} rounded="lg" shadow="sm" overflowX="auto">
          <Table variant="simple">
            <Thead>
              <Tr>
                <Th>Stock Code</Th>
                <Th>Description</Th>
                <Th isNumeric>Unit Price</Th>
                <Th>Country</Th>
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
      {!loading && detectedClass && products.length === 0 && lookupStatus === 'ok' && (
        <Box bg="white" p={6} rounded="lg" shadow="sm">
          <Text color="gray.600">No similar products were returned for this image.</Text>
        </Box>
      )}
    </VStack>
  )
}

export default ProductImagePage 